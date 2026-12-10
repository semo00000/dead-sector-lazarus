import * as THREE from 'three';
import {
  getWeaponChainTargets,
  getWeaponDamage,
  getWeaponMagSize,
  getWeaponPapTier,
  getWeaponPenetration,
  getWeaponRpm,
  getWeaponSplash,
  WEAPONS,
} from '../config/weapons';
import { cloneModelWithUniqueMaterials, type LoadedAssets } from './AssetLoader';
import type {
  AABB,
  AmmoModId,
  PlayerState,
  WeaponId,
  WeaponInstance,
  WeaponSpec,
} from '../types';

export interface WeaponFireEvent {
  origin: THREE.Vector3;
  directions: THREE.Vector3[];
  weapon: WeaponInstance;
  spec: WeaponSpec;
  damage: number;
  penetration: number;
  range: number;
  isWonderRay: boolean;
  isRayGunMk2: boolean;
  isThundergun: boolean;
  isWunderwaffe: boolean;
  chainTargets: number;
  ammoMod: AmmoModId;
  papTier: 0 | 1 | 2 | 3;
  splash: { radius: number; damage: number } | null;
  knockbackForce: number;
  muzzleWorldPos: THREE.Vector3;
}

export interface GrenadeDetonationEvent {
  position: THREE.Vector3;
  radius: number;
  damage: number;
}

export interface MonkeyBombDetonationEvent {
  position: THREE.Vector3;
  radius: number;
  damage: number;
}

interface GlowEntry {
  mat: THREE.MeshStandardMaterial;
  baseIntensity: number;
}

interface BuiltWeaponModel {
  root: THREE.Group;
  hipPos: THREE.Vector3;
  adsPos: THREE.Vector3;
  muzzleTip: THREE.Vector3;
  muzzleTipLeft?: THREE.Vector3;
  magMesh?: THREE.Object3D;
  magBasePos?: THREE.Vector3;
  boltMesh?: THREE.Object3D;
  boltBasePos?: THREE.Vector3;
  breakBarrelGroup?: THREE.Object3D;
  spinCore?: THREE.Object3D;
  glowMaterials: THREE.MeshStandardMaterial[];
  glowEntries?: GlowEntry[];
  ammoBars?: THREE.MeshStandardMaterial[];
  dualRight?: THREE.Group;
  dualLeft?: THREE.Group;
  dualHipSpread?: number;
  dualAdsSpread?: number;
  muzzleFlash: THREE.Group;
  muzzleFlashLeft?: THREE.Group;
  flashColor: number;
  isDual?: boolean;
  isGlb?: boolean;
}

interface GlbWeaponTuning {
  scale: number;
  hipPos: [number, number, number];
  adsPos: [number, number, number];
  flashSize: number;
}

const GLB_WEAPON_TUNING: Record<WeaponId, GlbWeaponTuning> = {
  m1911: { scale: 1.15, hipPos: [0.17, -0.15, -0.34], adsPos: [0, -0.051, -0.27], flashSize: 0.06 },
  m14: { scale: 1.05, hipPos: [0.19, -0.16, -0.34], adsPos: [0, -0.049, -0.26], flashSize: 0.085 },
  olympia: { scale: 1.05, hipPos: [0.19, -0.16, -0.35], adsPos: [0, -0.051, -0.27], flashSize: 0.115 },
  mp40: { scale: 1.08, hipPos: [0.18, -0.15, -0.33], adsPos: [0, -0.052, -0.26], flashSize: 0.075 },
  stakeout: { scale: 1.06, hipPos: [0.19, -0.16, -0.34], adsPos: [0, -0.05, -0.26], flashSize: 0.125 },
  ak74u: { scale: 1.08, hipPos: [0.19, -0.16, -0.32], adsPos: [0, -0.051, -0.25], flashSize: 0.085 },
  stg44: { scale: 1.05, hipPos: [0.19, -0.16, -0.34], adsPos: [0, -0.053, -0.26], flashSize: 0.09 },
  ppsh41: { scale: 1.06, hipPos: [0.19, -0.16, -0.33], adsPos: [0, -0.052, -0.26], flashSize: 0.085 },
  rpk: { scale: 1.05, hipPos: [0.21, -0.17, -0.35], adsPos: [0, -0.048, -0.27], flashSize: 0.105 },
  mg42: { scale: 1.04, hipPos: [0.22, -0.175, -0.36], adsPos: [0, -0.05, -0.27], flashSize: 0.115 },
  galil: { scale: 1.05, hipPos: [0.19, -0.16, -0.34], adsPos: [0, -0.064, -0.24], flashSize: 0.09 },
  l96a1: { scale: 1.02, hipPos: [0.21, -0.17, -0.36], adsPos: [0, -0.0765, -0.21], flashSize: 0.125 },
  raygun: { scale: 1.18, hipPos: [0.18, -0.16, -0.33], adsPos: [0, -0.071, -0.26], flashSize: 0.115 },
  raygun_mk2: { scale: 1.12, hipPos: [0.19, -0.16, -0.34], adsPos: [0, -0.068, -0.26], flashSize: 0.105 },
  thundergun: { scale: 1.08, hipPos: [0.22, -0.145, -0.35], adsPos: [0.05, -0.1, -0.3], flashSize: 0.18 },
  wunderwaffe: { scale: 1.06, hipPos: [0.21, -0.16, -0.35], adsPos: [0, -0.068, -0.26], flashSize: 0.145 },
};

interface ActiveGrenade {
  mesh: THREE.Group;
  ledMat: THREE.MeshBasicMaterial;
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  spin: THREE.Vector3;
  fuse: number;
  age: number;
}

interface ActiveMonkeyBomb {
  mesh: THREE.Group;
  bodyGroup: THREE.Object3D;
  ledMat: THREE.MeshBasicMaterial;
  leftArm?: THREE.Object3D;
  rightArm?: THREE.Object3D;
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  fuse: number;
  age: number;
  baseYaw: number;
}

const KNIFE_DURATION = 0.42;
const KNIFE_IMPACT_TIME = 0.13;
const KNIFE_COOLDOWN = 0.52;
const EQUIP_DURATION = 0.24;
const BURST_SHOT_INTERVAL = 0.055;
const SLIDE_CANT_ROLL = THREE.MathUtils.degToRad(-22);

const GRENADE_RADIUS = 0.12;
const GRENADE_EXPLOSION_RADIUS = 5.5;
const GRENADE_EXPLOSION_DAMAGE = 1150;

const MONKEY_RADIUS = 0.16;
const MONKEY_FUSE_DURATION = 5.5;
const MONKEY_EXPLOSION_RADIUS = 7.0;
const MONKEY_EXPLOSION_DAMAGE = 3500;

const PAP_TIER_COLORS: Record<0 | 1 | 2 | 3, number> = {
  0: 0x38bdf8,
  1: 0x38bdf8, // Tier 1: Electric Cyan
  2: 0xc084fc, // Tier 2: Arcane Violet
  3: 0xfbbf24, // Tier 3: Molten Gold
};

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function disposeObject3D(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.geometry && !mesh.userData?.sharedGeometry) {
      mesh.geometry.dispose();
    }
    if (mesh.material) {
      if (Array.isArray(mesh.material)) {
        for (const m of mesh.material) m.dispose();
      } else {
        mesh.material.dispose();
      }
    }
  });
}

export class WeaponSystem {
  viewmodelScene: THREE.Scene;
  viewmodelCamera: THREE.PerspectiveCamera;
  isReloading = false;
  reloadProgress = 0;
  crosshairSpread = 16;

  private papCamoTex: THREE.Texture;
  private assets: LoadedAssets | null = null;
  private readonly weaponAnchor = new THREE.Group();
  private readonly muzzleLight: THREE.PointLight;
  private readonly knifeGroup: THREE.Group;
  private readonly sniperScopeOverlay: THREE.Group;
  private readonly heldGrenadeGroup: THREE.Group;
  private readonly heldGrenadeLedMat: THREE.MeshBasicMaterial;

  private activeModel: BuiltWeaponModel | null = null;
  private currentWeaponId: WeaponId | null = null;
  private currentUpgraded = false;
  private currentPapTier: 0 | 1 | 2 | 3 = 0;
  private reloadingWeapon: WeaponInstance | null = null;

  // Timers & animation channels
  private time = 0;
  private fireCooldown = 0;
  private dryFireCooldown = 0;
  private burstShotsRemaining = 0;
  private burstShotTimer = 0;
  private burstWeaponId: WeaponId | null = null;
  private reloadTimer = 0;
  private reloadDuration = 1.5;
  private equipTimer = 0;
  private knifeTimer = 0;
  private knifeCooldown = 0;
  private knifeImpactTriggered = false;
  private knifeImpactPending = false;
  private grenadeThrowAnim = 0;

  private adsLerp = 0;
  private sprintLerp = 0;
  private slideLerp = 0;
  private swayPhase = 0;
  private recoilZ = 0;
  private recoilRotX = 0;
  private recoilRoll = 0;
  private boltKick = 0;
  private muzzleFlashTimer = 0;
  private dualLeftShot = false;
  private dualRightKick = 0;
  private dualLeftKick = 0;
  private fireSpreadKick = 0;

  private readonly activeGrenades: ActiveGrenade[] = [];
  private readonly activeMonkeyBombs: ActiveMonkeyBomb[] = [];
  private readonly rendererSize = new THREE.Vector2();

  constructor(papCamoTex: THREE.CanvasTexture) {
    this.papCamoTex = papCamoTex;
    this.viewmodelScene = new THREE.Scene();

    const aspect =
      typeof window !== 'undefined' && window.innerHeight > 0
        ? window.innerWidth / window.innerHeight
        : 16 / 9;
    this.viewmodelCamera = new THREE.PerspectiveCamera(60, aspect, 0.02, 10);

    // Rich 3-point + bounce viewmodel lighting so PBR GLB and procedural guns read sharply
    const hemi = new THREE.HemisphereLight(0xf1f5f9, 0x1e293b, 1.65);
    this.viewmodelScene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 2.25);
    keyLight.position.set(1.6, 2.2, 2.0);
    this.viewmodelScene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 1.25);
    rimLight.position.set(-2.0, 1.1, -1.5);
    this.viewmodelScene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.65);
    fillLight.position.set(0.2, -1.2, 1.5);
    this.viewmodelScene.add(fillLight);

    this.muzzleLight = new THREE.PointLight(0xffcc66, 0, 3.2);
    this.muzzleLight.position.set(0.18, -0.1, -0.75);
    this.viewmodelScene.add(this.muzzleLight);

    this.viewmodelScene.add(this.weaponAnchor);

    this.knifeGroup = this.buildKnifeMesh();
    this.knifeGroup.visible = false;
    this.viewmodelScene.add(this.knifeGroup);

    this.sniperScopeOverlay = this.buildSniperScopeOverlay();
    this.sniperScopeOverlay.visible = false;
    this.viewmodelScene.add(this.sniperScopeOverlay);

    const held = this.buildHeldGrenadeMesh();
    this.heldGrenadeGroup = held.group;
    this.heldGrenadeLedMat = held.ledMat;
    this.heldGrenadeGroup.visible = false;
    this.viewmodelScene.add(this.heldGrenadeGroup);
  }

  public setAssets(assets: LoadedAssets): void {
    this.assets = assets;

    if (assets.textures.papCamo) {
      const tex = assets.textures.papCamo;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(2, 2);
      tex.needsUpdate = true;
      this.papCamoTex = tex;
    }

    if (assets.weapons.knife) {
      while (this.knifeGroup.children.length > 0) {
        const child = this.knifeGroup.children[0];
        this.knifeGroup.remove(child);
        disposeObject3D(child);
      }
      const knifeClone = cloneModelWithUniqueMaterials(assets.weapons.knife);
      knifeClone.traverse((o) => {
        o.userData.sharedGeometry = true;
      });
      // Orient Blender knife (blade along -Z) upright along +Y to match slash animation pivot
      knifeClone.rotation.set(Math.PI / 2, 0, 0);
      knifeClone.scale.setScalar(1.32);
      knifeClone.position.set(0, 0.03, 0);
      this.knifeGroup.add(knifeClone);

      const gloveMat = new THREE.MeshStandardMaterial({ color: 0x1f242c, roughness: 0.88 });
      this.addBox(this.knifeGroup, 0.062, 0.085, 0.07, gloveMat, 0, -0.05, 0.012);
    }

    if (this.currentWeaponId !== null) {
      this.rebuildActiveWeapon(this.currentWeaponId, this.currentPapTier, false);
    }
  }

  syncActiveWeapon(weapon: WeaponInstance): void {
    const papTier = getWeaponPapTier(weapon);
    if (
      this.currentWeaponId === weapon.id &&
      this.currentPapTier === papTier &&
      this.activeModel
    ) {
      return;
    }

    this.rebuildActiveWeapon(weapon.id, papTier, true);
  }

  private rebuildActiveWeapon(
    id: WeaponId,
    papTier: 0 | 1 | 2 | 3,
    resetAnimState: boolean
  ): void {
    if (this.activeModel) {
      this.weaponAnchor.remove(this.activeModel.root);
      disposeObject3D(this.activeModel.root);
      this.activeModel = null;
    }

    this.currentWeaponId = id;
    this.currentPapTier = papTier;
    this.currentUpgraded = papTier > 0;

    const glbTemplate = this.assets?.weapons[id];
    this.activeModel = glbTemplate
      ? this.buildGlbWeaponModel(id, papTier, glbTemplate)
      : this.buildWeaponModel(id, papTier);
    this.weaponAnchor.add(this.activeModel.root);

    if (resetAnimState) {
      this.equipTimer = EQUIP_DURATION;
      this.fireCooldown = 0;
      this.burstShotsRemaining = 0;
      this.burstShotTimer = 0;
      this.burstWeaponId = null;
      this.recoilZ = 0;
      this.recoilRotX = 0;
      this.recoilRoll = 0;
      this.boltKick = 0;
      this.muzzleFlashTimer = 0;
      this.cancelReload();
    }
  }

  hasPendingBurst(): boolean {
    return this.burstShotsRemaining > 0;
  }

  startReload(weapon: WeaponInstance, hasSpeedCola: boolean): boolean {
    if (this.isReloading || this.knifeTimer > 0) return false;
    const magSize = getWeaponMagSize(weapon);
    if (weapon.ammoInMag >= magSize || weapon.reserveAmmo <= 0) return false;

    const spec = WEAPONS[weapon.id];
    this.burstShotsRemaining = 0;
    this.burstShotTimer = 0;
    this.burstWeaponId = null;
    this.isReloading = true;
    this.reloadTimer = 0;
    this.reloadDuration = Math.max(0.35, spec.reloadTime * (hasSpeedCola ? 0.5 : 1.0));
    this.reloadProgress = 0;
    this.reloadingWeapon = weapon;
    return true;
  }

  cancelReload(): void {
    this.isReloading = false;
    this.reloadTimer = 0;
    this.reloadProgress = 0;
    this.reloadingWeapon = null;
    if (this.activeModel?.magMesh && this.activeModel.magBasePos) {
      this.activeModel.magMesh.position.copy(this.activeModel.magBasePos);
      this.activeModel.magMesh.rotation.set(0, 0, 0);
    }
    if (this.activeModel?.breakBarrelGroup) {
      this.activeModel.breakBarrelGroup.rotation.x = 0;
    }
  }

  tryFire(
    player: PlayerState,
    camera: THREE.PerspectiveCamera,
    fireHeld: boolean,
    fireJustPressed: boolean,
    hasDoubleTap: boolean,
    spreadMult?: number,
    recoilMult?: number,
    hasDeadshot = false
  ): {
    fired: boolean;
    dryFire: boolean;
    event?: WeaponFireEvent;
    recoilPitch: number;
    recoilYaw: number;
  } {
    const weapon = player.weapons[player.activeWeaponIndex];
    if (!weapon) {
      return { fired: false, dryFire: false, recoilPitch: 0, recoilYaw: 0 };
    }

    const papTier = getWeaponPapTier(weapon);
    if (this.currentWeaponId !== weapon.id || this.currentPapTier !== papTier) {
      this.syncActiveWeapon(weapon);
    }

    if (
      this.isReloading ||
      this.knifeTimer > 0 ||
      this.equipTimer > 0.14 ||
      player.cookingGrenade ||
      player.isDowned
    ) {
      this.burstShotsRemaining = 0;
      this.burstShotTimer = 0;
      this.burstWeaponId = null;
      return { fired: false, dryFire: false, recoilPitch: 0, recoilYaw: 0 };
    }

    const spec = WEAPONS[weapon.id];
    const effectiveRpm = getWeaponRpm(weapon) * (hasDoubleTap ? 1.33 : 1.0);

    // Check active multi-round burst follow-up shots (e.g. Ray Gun Mark II 3-round burst)
    const isBurstFollowUp =
      this.burstShotsRemaining > 0 && this.burstWeaponId === weapon.id;

    if (isBurstFollowUp) {
      if (this.burstShotTimer > 0) {
        return { fired: false, dryFire: false, recoilPitch: 0, recoilYaw: 0 };
      }
      if (weapon.ammoInMag <= 0) {
        this.burstShotsRemaining = 0;
        this.burstShotTimer = 0;
        this.burstWeaponId = null;
        return { fired: false, dryFire: false, recoilPitch: 0, recoilYaw: 0 };
      }

      weapon.ammoInMag -= 1;
      this.burstShotsRemaining -= 1;
      if (this.burstShotsRemaining > 0 && weapon.ammoInMag > 0) {
        this.burstShotTimer = BURST_SHOT_INTERVAL;
      } else {
        this.burstShotsRemaining = 0;
        this.burstShotTimer = 0;
        this.burstWeaponId = null;
      }
    } else {
      // Clear stale burst if weapon changed
      if (this.burstShotsRemaining > 0) {
        this.burstShotsRemaining = 0;
        this.burstShotTimer = 0;
        this.burstWeaponId = null;
      }

      const wantsTrigger =
        spec.fireMode === 'auto' ? fireHeld || fireJustPressed : fireJustPressed;
      if (!wantsTrigger) {
        return { fired: false, dryFire: false, recoilPitch: 0, recoilYaw: 0 };
      }

      if (this.fireCooldown > 0) {
        return { fired: false, dryFire: false, recoilPitch: 0, recoilYaw: 0 };
      }

      if (weapon.ammoInMag <= 0) {
        const shouldDryFire = fireJustPressed || this.dryFireCooldown <= 0;
        if (shouldDryFire) {
          this.dryFireCooldown = 0.28;
        }
        return { fired: false, dryFire: shouldDryFire, recoilPitch: 0, recoilYaw: 0 };
      }

      // Consume 1 ammo & set fire rate cooldown (Double Tap II boosts RPM by 1.33x)
      weapon.ammoInMag -= 1;
      if (spec.fireMode === 'burst') {
        const burstCount = Math.max(1, spec.burstCount ?? 3);
        const remaining = Math.min(burstCount - 1, weapon.ammoInMag);
        this.burstShotsRemaining = remaining;
        this.burstShotTimer = remaining > 0 ? BURST_SHOT_INTERVAL : 0;
        this.burstWeaponId = remaining > 0 ? weapon.id : null;
        const minBurstCycle = (burstCount - 1) * BURST_SHOT_INTERVAL + 0.06;
        this.fireCooldown = Math.max(60 / effectiveRpm, minBurstCycle);
      } else {
        this.fireCooldown = 60 / effectiveRpm;
      }
    }

    const isWonderRay = spec.weaponClass === 'wonder_ray';
    const isRayGunMk2 = spec.weaponClass === 'wonder_ray_burst';
    const isThundergun = spec.weaponClass === 'wonder_thunder';
    const isWunderwaffe = spec.weaponClass === 'wonder_waffle';

    // Camera basis for accurate spread rays
    camera.updateMatrixWorld();
    const origin = camera.getWorldPosition(new THREE.Vector3());
    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward).normalize();
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion).normalize();

    // Effective spread angle (radians) with stance & Deadshot Daiquiri (-40%) modifiers
    const stanceSpreadMult =
      spreadMult !== undefined
        ? spreadMult
        : player.isSliding
          ? 0.85
          : player.isCrouching
            ? 0.65
            : 1.0;
    const deadshotMult = hasDeadshot ? 0.6 : 1.0;

    let spread = lerp(spec.hipSpread, spec.adsSpread, this.adsLerp) * stanceSpreadMult * deadshotMult;
    if (!player.isGrounded) spread *= 1.45;
    spread += this.fireSpreadKick * (this.adsLerp > 0.5 ? 0.004 : 0.012) * deadshotMult;

    // Double Tap II fires 2x projectiles/pellets without consuming extra ammo!
    const projectileCount =
      isThundergun || isWunderwaffe
        ? 1
        : hasDoubleTap
          ? spec.pellets * 2
          : spec.pellets;

    const directions: THREE.Vector3[] = [];
    if (isThundergun) {
      directions.push(forward.clone());
    } else {
      for (let i = 0; i < projectileCount; i++) {
        // Keep the second Double-Tap twin bullet tight on rifles/pistols/snipers
        const shotSpread =
          spec.pellets === 1 && i === 1 ? spread * 0.55 + 0.003 : spread;
        const angle = Math.random() * Math.PI * 2;
        const radius = Math.sqrt(Math.random()) * shotSpread;
        const sx = Math.cos(angle) * radius;
        const sy = Math.sin(angle) * radius;
        const dir = forward
          .clone()
          .addScaledVector(right, sx)
          .addScaledVector(up, sy)
          .normalize();
        directions.push(dir);
      }
    }

    // Viewmodel recoil kick, bolt blowback & muzzle flash
    const kickScale = isThundergun
      ? 2.1
      : isWunderwaffe
        ? 1.55
        : isRayGunMk2
          ? 0.68
          : spec.weaponClass === 'shotgun' || spec.weaponClass === 'sniper'
            ? 1.5
            : 1.0;
    this.recoilZ = Math.min(0.14, this.recoilZ + 0.045 * kickScale);
    this.recoilRotX = Math.min(0.32, this.recoilRotX + 0.095 * kickScale);
    this.recoilRoll = (Math.random() * 2 - 1) * 0.045 * kickScale;
    this.boltKick = 1.0;
    this.muzzleFlashTimer = isRayGunMk2 ? 0.04 : 0.055;
    this.fireSpreadKick = Math.min(
      1.6,
      this.fireSpreadKick + (spec.weaponClass === 'shotgun' ? 0.85 : isRayGunMk2 ? 0.2 : 0.35)
    );

    if (this.activeModel?.isDual) {
      this.dualLeftShot = !this.dualLeftShot;
      if (this.dualLeftShot) {
        this.dualLeftKick = 1.0;
      } else {
        this.dualRightKick = 1.0;
      }
    }

    // Compute exact 3D world-space muzzle tip position for tracers / bolts
    const muzzleWorldPos = this.computeMuzzleWorldPosition(camera);

    // Muzzle flash light
    if (this.activeModel) {
      this.muzzleLight.color.setHex(this.activeModel.flashColor);
      this.muzzleLight.intensity = isThundergun ? 7.0 : isWunderwaffe ? 6.4 : 5.2;
      this.randomizeMuzzleFlash(this.activeModel);
    }

    const adsRecoilMult = lerp(1.0, 0.72, this.adsLerp);
    const stanceRecoilMult =
      recoilMult !== undefined
        ? recoilMult
        : player.isSliding
          ? 0.85
          : player.isCrouching
            ? 0.7
            : 1.0;
    const burstRecoilScale = isRayGunMk2 ? 0.55 : 1.0;
    const recoilPitch =
      spec.recoilPitch * adsRecoilMult * stanceRecoilMult * deadshotMult * burstRecoilScale;
    const recoilYaw =
      (Math.random() * 2 - 1) *
      spec.recoilYaw *
      adsRecoilMult *
      stanceRecoilMult *
      deadshotMult *
      burstRecoilScale;

    const event: WeaponFireEvent = {
      origin,
      directions,
      weapon,
      spec,
      damage: getWeaponDamage(weapon),
      penetration: getWeaponPenetration(weapon),
      range: spec.range,
      isWonderRay,
      isRayGunMk2,
      isThundergun,
      isWunderwaffe,
      chainTargets: getWeaponChainTargets(weapon),
      ammoMod: weapon.ammoMod ?? 'none',
      papTier,
      splash: getWeaponSplash(weapon),
      knockbackForce: spec.knockbackForce ?? 0,
      muzzleWorldPos,
    };

    return {
      fired: true,
      dryFire: false,
      event,
      recoilPitch,
      recoilYaw,
    };
  }

  tryKnife(player: PlayerState): boolean {
    if (player.isDowned || this.knifeCooldown > 0 || player.cookingGrenade) {
      return false;
    }
    this.cancelReload();
    this.burstShotsRemaining = 0;
    this.burstShotTimer = 0;
    this.burstWeaponId = null;
    this.knifeTimer = KNIFE_DURATION;
    this.knifeCooldown = KNIFE_COOLDOWN;
    this.knifeImpactTriggered = false;
    this.knifeImpactPending = false;
    return true;
  }

  consumeKnifeImpact(): boolean {
    if (!this.knifeImpactPending) return false;
    this.knifeImpactPending = false;
    return true;
  }

  throwGrenade(
    origin: THREE.Vector3,
    dir: THREE.Vector3,
    fuseRemaining: number,
    worldScene: THREE.Scene
  ): void {
    const built = this.buildWorldGrenadeMesh();
    const throwDir = dir.clone().normalize();
    const spawnPos = origin.clone().addScaledVector(throwDir, 0.45);
    spawnPos.y = Math.max(0.25, spawnPos.y - 0.1);
    built.group.position.copy(spawnPos);
    worldScene.add(built.group);

    const velocity = throwDir.multiplyScalar(14.5);
    velocity.y += 2.65;

    this.activeGrenades.push({
      mesh: built.group,
      ledMat: built.ledMat,
      position: spawnPos,
      velocity,
      spin: new THREE.Vector3(
        (Math.random() - 0.5) * 14,
        (Math.random() - 0.5) * 10,
        (Math.random() - 0.5) * 14
      ),
      fuse: Math.max(0.05, fuseRemaining),
      age: 0,
    });

    this.grenadeThrowAnim = 0.3;
  }

  throwMonkeyBomb(
    origin: THREE.Vector3,
    dir: THREE.Vector3,
    worldScene: THREE.Scene
  ): void {
    const built = this.buildWorldMonkeyBombMesh();
    const throwDir = dir.clone().normalize();
    const spawnPos = origin.clone().addScaledVector(throwDir, 0.5);
    spawnPos.y = Math.max(0.3, spawnPos.y - 0.12);
    const baseYaw = Math.atan2(throwDir.x, throwDir.z) + Math.PI;
    built.group.position.copy(spawnPos);
    built.group.rotation.y = baseYaw;
    worldScene.add(built.group);

    const velocity = throwDir.multiplyScalar(12.2);
    velocity.y += 2.8;

    this.activeMonkeyBombs.push({
      mesh: built.group,
      bodyGroup: built.bodyGroup,
      ledMat: built.ledMat,
      leftArm: built.leftArm,
      rightArm: built.rightArm,
      position: spawnPos,
      velocity,
      fuse: MONKEY_FUSE_DURATION,
      age: 0,
      baseYaw,
    });

    this.grenadeThrowAnim = 0.3;
  }

  getActiveMonkeyBombPosition(): THREE.Vector3 | null {
    if (this.activeMonkeyBombs.length === 0) return null;
    return this.activeMonkeyBombs[this.activeMonkeyBombs.length - 1].position.clone();
  }

  update(
    dt: number,
    player: PlayerState,
    moveSpeedRatio: number,
    worldScene: THREE.Scene,
    colliders: AABB[]
  ): {
    reloadFinished: boolean;
    detonations: GrenadeDetonationEvent[];
    monkeyDetonations: MonkeyBombDetonationEvent[];
  } {
    const safeDt = clamp(dt, 0, 0.1);
    this.time += safeDt;

    const activeWeapon = player.weapons[player.activeWeaponIndex];
    if (activeWeapon) {
      const papTier = getWeaponPapTier(activeWeapon);
      if (this.currentWeaponId !== activeWeapon.id || this.currentPapTier !== papTier) {
        this.syncActiveWeapon(activeWeapon);
      }
    }

    // Cooldowns & burst spacing timer
    this.fireCooldown = Math.max(0, this.fireCooldown - safeDt);
    this.dryFireCooldown = Math.max(0, this.dryFireCooldown - safeDt);
    this.burstShotTimer = Math.max(0, this.burstShotTimer - safeDt);
    this.equipTimer = Math.max(0, this.equipTimer - safeDt);
    this.knifeCooldown = Math.max(0, this.knifeCooldown - safeDt);
    this.grenadeThrowAnim = Math.max(0, this.grenadeThrowAnim - safeDt);
    this.fireSpreadKick = Math.max(0, this.fireSpreadKick - safeDt * 3.8);

    if (
      this.burstShotsRemaining > 0 &&
      (!activeWeapon || activeWeapon.id !== this.burstWeaponId || player.isDowned)
    ) {
      this.burstShotsRemaining = 0;
      this.burstShotTimer = 0;
      this.burstWeaponId = null;
    }

    // Reload progression
    let reloadFinished = false;
    if (this.isReloading) {
      if (!activeWeapon || this.reloadingWeapon !== activeWeapon) {
        this.cancelReload();
      } else {
        this.reloadTimer += safeDt;
        this.reloadProgress = clamp(this.reloadTimer / this.reloadDuration, 0, 1);
        if (this.reloadTimer >= this.reloadDuration) {
          const magSize = getWeaponMagSize(activeWeapon);
          const needed = Math.max(0, magSize - activeWeapon.ammoInMag);
          const transfer = Math.min(needed, activeWeapon.reserveAmmo);
          activeWeapon.ammoInMag += transfer;
          activeWeapon.reserveAmmo -= transfer;
          this.cancelReload();
          reloadFinished = true;
        }
      }
    }

    // Knife animation & impact trigger
    if (this.knifeTimer > 0) {
      this.knifeTimer = Math.max(0, this.knifeTimer - safeDt);
      const elapsed = KNIFE_DURATION - this.knifeTimer;
      if (!this.knifeImpactTriggered && elapsed >= KNIFE_IMPACT_TIME) {
        this.knifeImpactTriggered = true;
        this.knifeImpactPending = true;
      }
    }

    // Dynamic crosshair spread (pixels)
    const spec = activeWeapon ? WEAPONS[activeWeapon.id] : WEAPONS.m1911;
    const basePx = clamp(spec.hipSpread * 420, 10, 56);
    const stanceFactor = player.isSliding ? 0.85 : player.isCrouching ? 0.65 : 1.0;
    const deadshotFactor = player.perks.has('deadshot') ? 0.65 : 1.0;
    const moveFactor = 1.0 + clamp(moveSpeedRatio, 0, 1.5) * 0.65;
    const airFactor = player.isGrounded ? 1.0 : 1.45;
    const rawSpread =
      (basePx * stanceFactor * deadshotFactor * moveFactor * airFactor + this.fireSpreadKick * 24) *
      (1 - this.adsLerp * 0.85);
    const targetSpread = Math.max(4, rawSpread);
    this.crosshairSpread += (targetSpread - this.crosshairSpread) * (1 - Math.exp(-18 * safeDt));

    // Viewmodel animations
    this.updateViewmodelAnimation(safeDt, player, moveSpeedRatio, activeWeapon);

    // Update bouncing 3D grenades & Monkey Bombs
    const detonations = this.updateGrenades(safeDt, worldScene, colliders);
    const monkeyDetonations = this.updateMonkeyBombs(safeDt, worldScene, colliders);

    return { reloadFinished, detonations, monkeyDetonations };
  }

  renderViewmodel(renderer: THREE.WebGLRenderer): void {
    renderer.getSize(this.rendererSize);
    if (this.rendererSize.y > 0) {
      const aspect = this.rendererSize.x / this.rendererSize.y;
      if (Math.abs(this.viewmodelCamera.aspect - aspect) > 0.005) {
        this.viewmodelCamera.aspect = aspect;
        this.viewmodelCamera.updateProjectionMatrix();
      }
    }

    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(this.viewmodelScene, this.viewmodelCamera);
    renderer.autoClear = prevAutoClear;
  }

  reset(worldScene: THREE.Scene): void {
    for (const g of this.activeGrenades) {
      worldScene.remove(g.mesh);
      disposeObject3D(g.mesh);
    }
    this.activeGrenades.length = 0;

    for (const m of this.activeMonkeyBombs) {
      worldScene.remove(m.mesh);
      disposeObject3D(m.mesh);
    }
    this.activeMonkeyBombs.length = 0;

    this.cancelReload();
    this.fireCooldown = 0;
    this.dryFireCooldown = 0;
    this.burstShotsRemaining = 0;
    this.burstShotTimer = 0;
    this.burstWeaponId = null;
    this.equipTimer = 0;
    this.knifeTimer = 0;
    this.knifeCooldown = 0;
    this.knifeImpactTriggered = false;
    this.knifeImpactPending = false;
    this.grenadeThrowAnim = 0;
    this.adsLerp = 0;
    this.sprintLerp = 0;
    this.slideLerp = 0;
    this.recoilZ = 0;
    this.recoilRotX = 0;
    this.recoilRoll = 0;
    this.boltKick = 0;
    this.muzzleFlashTimer = 0;
    this.muzzleLight.intensity = 0;
    this.fireSpreadKick = 0;
    this.crosshairSpread = 16;
    this.knifeGroup.visible = false;
    this.heldGrenadeGroup.visible = false;
    this.sniperScopeOverlay.visible = false;
    this.weaponAnchor.visible = true;
  }

  // ==========================================================================
  // Viewmodel Animation, Grenade & Monkey Bomb Physics
  // ==========================================================================

  private updateViewmodelAnimation(
    dt: number,
    player: PlayerState,
    moveSpeedRatio: number,
    activeWeapon?: WeaponInstance
  ): void {
    const model = this.activeModel;
    const spec = activeWeapon ? WEAPONS[activeWeapon.id] : WEAPONS.m1911;

    // ADS, Sprint & Tactical Slide smooth transitions
    const wantsAds =
      player.isAds &&
      !this.isReloading &&
      this.knifeTimer <= 0 &&
      !player.cookingGrenade &&
      !player.isDowned;
    const adsRate = spec.weaponClass === 'lmg' || spec.weaponClass === 'sniper' ? 8.5 : 13.5;
    this.adsLerp += ((wantsAds ? 1 : 0) - this.adsLerp) * (1 - Math.exp(-adsRate * dt));

    const wantsSprint =
      player.isSprinting &&
      !player.isSliding &&
      !this.isReloading &&
      this.knifeTimer <= 0 &&
      this.fireCooldown <= 0.04 &&
      !player.cookingGrenade &&
      !wantsAds;
    this.sprintLerp += ((wantsSprint ? 1 : 0) - this.sprintLerp) * (1 - Math.exp(-11 * dt));

    const wantsSlideCant =
      player.isSliding &&
      !this.isReloading &&
      this.knifeTimer <= 0 &&
      !player.cookingGrenade &&
      !player.isDowned;
    this.slideLerp += ((wantsSlideCant ? 1 : 0) - this.slideLerp) * (1 - Math.exp(-14 * dt));

    // Recoil spring decay
    const recoilDecay = Math.exp(-15 * dt);
    this.recoilZ *= recoilDecay;
    this.recoilRotX *= recoilDecay;
    this.recoilRoll *= recoilDecay;
    this.boltKick = Math.max(0, this.boltKick - dt * (spec.id === 'stakeout' ? 2.6 : 11));
    this.dualRightKick = Math.max(0, this.dualRightKick - dt * 11);
    this.dualLeftKick = Math.max(0, this.dualLeftKick - dt * 11);

    // Muzzle flash fade
    if (this.muzzleFlashTimer > 0) {
      this.muzzleFlashTimer = Math.max(0, this.muzzleFlashTimer - dt);
    }
    this.muzzleLight.intensity *= Math.exp(-36 * dt);

    // Weapon sway / walk bob
    const swaySpeed = player.isSprinting ? 11.5 : 7.8;
    const clampedMove = clamp(moveSpeedRatio, 0, 1.5);
    this.swayPhase += dt * (clampedMove > 0.08 ? swaySpeed * Math.max(0.5, clampedMove) : 1.7);

    if (model) {
      // Base hip <-> ADS pose
      const pos = this.weaponAnchor.position;
      pos.lerpVectors(model.hipPos, model.adsPos, this.adsLerp);

      const bobAmp = lerp(1.0, 0.1, this.adsLerp) * (1 - this.slideLerp * 0.75);
      if (clampedMove > 0.08 && player.isGrounded && !player.isSliding) {
        const strength = (player.isSprinting ? 0.022 : 0.012) * Math.min(1.2, clampedMove) * bobAmp;
        pos.x += Math.cos(this.swayPhase) * strength;
        pos.y += Math.abs(Math.sin(this.swayPhase)) * -strength * 1.15;
      } else {
        // Gentle breathing idle sway
        pos.y += Math.sin(this.swayPhase) * 0.0028 * bobAmp;
        pos.x += Math.cos(this.swayPhase * 0.5) * 0.0018 * bobAmp;
      }

      // Sprint tilt pose
      let rotX = 0;
      let rotY = 0;
      let rotZ = 0;
      if (this.sprintLerp > 0.001) {
        pos.x -= 0.075 * this.sprintLerp;
        pos.y -= 0.055 * this.sprintLerp;
        pos.z += 0.02 * this.sprintLerp;
        rotY += 0.44 * this.sprintLerp;
        rotX -= 0.16 * this.sprintLerp;
        rotZ += 0.12 * this.sprintLerp;
      }

      // Tactical Slide viewmodel cant (-22 deg Z roll + slight downward/inward tuck)
      if (this.slideLerp > 0.001) {
        pos.x -= 0.045 * this.slideLerp;
        pos.y -= 0.048 * this.slideLerp;
        pos.z += 0.018 * this.slideLerp;
        rotY += 0.08 * this.slideLerp;
        rotZ += SLIDE_CANT_ROLL * this.slideLerp;
      }

      // Equip raise animation
      if (this.equipTimer > 0) {
        const t = this.equipTimer / EQUIP_DURATION;
        const ease = t * t;
        pos.y -= 0.34 * ease;
        rotX -= 0.55 * ease;
      }

      // Reload animation (tilt + magazine drop/reinsert + break-barrel for Olympia)
      if (this.isReloading) {
        const p = this.reloadProgress;
        const lift = Math.sin(p * Math.PI);
        pos.y -= 0.11 * lift;
        pos.x -= 0.04 * lift;
        rotZ += 0.52 * lift;
        rotX += 0.24 * lift;

        if (model.breakBarrelGroup) {
          const openAngle = p < 0.2 ? p / 0.2 : p > 0.8 ? (1 - p) / 0.2 : 1;
          model.breakBarrelGroup.rotation.x = -0.58 * openAngle;
        }
        if (model.magMesh && model.magBasePos) {
          let drop = 0;
          if (p >= 0.18 && p < 0.52) {
            drop = (p - 0.18) / 0.34;
          } else if (p >= 0.52 && p < 0.82) {
            drop = 1 - (p - 0.52) / 0.3;
          }
          model.magMesh.position.copy(model.magBasePos);
          model.magMesh.position.y -= 0.22 * drop;
          model.magMesh.rotation.x = 0.25 * drop;
        }
      }

      // Hide/lower weapon while knifing or cooking/throwing grenade
      let stowFactor = 0;
      if (this.knifeTimer > 0) {
        const k = 1 - this.knifeTimer / KNIFE_DURATION;
        stowFactor = Math.sin(clamp(k, 0, 1) * Math.PI);
      }
      if (player.cookingGrenade) {
        stowFactor = Math.max(stowFactor, 0.85);
      } else if (this.grenadeThrowAnim > 0) {
        stowFactor = Math.max(stowFactor, this.grenadeThrowAnim / 0.3);
      }
      if (stowFactor > 0) {
        pos.y -= 0.38 * stowFactor;
        rotX -= 0.65 * stowFactor;
      }

      // Apply shot recoil kick
      pos.z += this.recoilZ;
      pos.y += this.recoilZ * 0.2;
      rotX += this.recoilRotX;
      rotZ += this.recoilRoll;

      this.weaponAnchor.rotation.set(rotX, rotY, rotZ);

      // Bolt / slide / shotgun pump blowback
      if (model.boltMesh && model.boltBasePos) {
        model.boltMesh.position.copy(model.boltBasePos);
        const kickDist =
          spec.id === 'stakeout' ? 0.072 : spec.id === 'm1911' ? 0.036 : 0.055;
        const pumpWave =
          spec.id === 'stakeout'
            ? Math.sin(this.boltKick * Math.PI)
            : this.boltKick;
        model.boltMesh.position.z += kickDist * pumpWave;
      }

      // Dual Mustang & Sally independent alternating recoil
      if (model.isDual && model.dualLeft && model.dualRight) {
        const spreadX = lerp(
          model.dualHipSpread ?? 0.21,
          model.dualAdsSpread ?? 0.115,
          this.adsLerp
        );
        model.dualRight.position.set(spreadX, 0, this.dualRightKick * 0.065);
        model.dualRight.rotation.x = this.dualRightKick * 0.26;
        model.dualLeft.position.set(-spreadX, 0, this.dualLeftKick * 0.065);
        model.dualLeft.rotation.x = this.dualLeftKick * 0.26;
      }

      // Wonder Weapon & PaP animated glowing cores
      if (model.spinCore) {
        const spinSpeed = 3.5 + this.currentPapTier * 2.0;
        model.spinCore.rotation.z += dt * spinSpeed;
      }
      const glowFreq = 3.2 + this.currentPapTier * 1.4;
      if (model.glowEntries && model.glowEntries.length > 0) {
        const wave = 0.88 + 0.22 * Math.sin(this.time * glowFreq);
        for (const entry of model.glowEntries) {
          entry.mat.emissiveIntensity = entry.baseIntensity * wave;
        }
      } else if (model.glowMaterials.length > 0) {
        const tierBoost = this.currentPapTier === 3 ? 1.35 : this.currentPapTier === 2 ? 1.15 : 1.0;
        const pulse = (0.85 + 0.35 * Math.sin(this.time * glowFreq)) * tierBoost;
        for (const mat of model.glowMaterials) {
          mat.emissiveIntensity = pulse;
        }
      }
      if (model.ammoBars && activeWeapon) {
        const magSize = getWeaponMagSize(activeWeapon);
        for (let i = 0; i < model.ammoBars.length; i++) {
          const threshold = ((i + 1) / model.ammoBars.length) * magSize;
          const lit = activeWeapon.ammoInMag >= threshold - 0.01;
          model.ammoBars[i].emissiveIntensity = lit ? 1.55 : 0.08;
        }
      }

      // Muzzle flash visibility
      const flashVisible = this.muzzleFlashTimer > 0;
      if (model.isDual && model.muzzleFlashLeft) {
        model.muzzleFlash.visible = flashVisible && !this.dualLeftShot;
        model.muzzleFlashLeft.visible = flashVisible && this.dualLeftShot;
      } else {
        model.muzzleFlash.visible = flashVisible;
      }

      // Clean telescopic sniper scope transition when fully ADS with L96A1
      const showSniperScope =
        this.currentWeaponId === 'l96a1' &&
        model.isGlb === true &&
        this.adsLerp > 0.78 &&
        !this.isReloading &&
        this.knifeTimer <= 0 &&
        !player.cookingGrenade &&
        !player.isDowned;
      this.sniperScopeOverlay.visible = showSniperScope;
      this.weaponAnchor.visible = !showSniperScope;
      if (showSniperScope) {
        // Subtle scope sway & shot kick
        const swayX = Math.cos(this.swayPhase * 0.7) * 0.0025;
        const swayY = Math.sin(this.swayPhase * 1.1) * 0.0025;
        this.sniperScopeOverlay.position.set(swayX, swayY + this.recoilRotX * 0.14, -0.5);
      }
    } else {
      this.sniperScopeOverlay.visible = false;
      this.weaponAnchor.visible = true;
    }

    // Knife slash animation
    if (this.knifeTimer > 0) {
      this.knifeGroup.visible = true;
      const p = 1 - this.knifeTimer / KNIFE_DURATION; // 0 -> 1
      const slash = Math.sin(clamp(p / 0.65, 0, 1) * Math.PI);
      const x = lerp(0.38, -0.44, Math.min(1, p * 1.45));
      const y = -0.14 + Math.sin(p * Math.PI) * 0.09 - (p > 0.65 ? (p - 0.65) * 0.8 : 0);
      const z = -0.32 - slash * 0.26;
      this.knifeGroup.position.set(x, y, z);
      this.knifeGroup.rotation.set(-0.2 + slash * 0.4, 0.7 - p * 2.1, -0.9 + p * 1.5);
    } else {
      this.knifeGroup.visible = false;
    }

    // Held cooking grenade animation
    if (player.cookingGrenade || this.grenadeThrowAnim > 0) {
      this.heldGrenadeGroup.visible = true;
      if (player.cookingGrenade) {
        const cookRatio = clamp(player.grenadeCookTime / 4.0, 0, 1);
        const tremor = cookRatio * 0.01;
        this.heldGrenadeGroup.position.set(
          0.14 + Math.sin(this.time * 42) * tremor,
          -0.16 + Math.cos(this.time * 38) * tremor + cookRatio * 0.04,
          -0.36 + cookRatio * 0.06
        );
        this.heldGrenadeGroup.rotation.set(0.25 + cookRatio * 0.35, -0.4, 0.2);
        const blinkFreq = cookRatio > 0.65 ? 26 : 10;
        const on = Math.sin(this.time * blinkFreq) > 0;
        this.heldGrenadeLedMat.color.setHex(on ? 0xff2222 : 0x330505);
      } else {
        const t = 1 - this.grenadeThrowAnim / 0.3;
        this.heldGrenadeGroup.position.set(0.14, -0.12 - t * 0.18, -0.36 - t * 0.45);
        this.heldGrenadeGroup.rotation.set(0.5 + t * 1.2, -0.2, 0);
      }
    } else {
      this.heldGrenadeGroup.visible = false;
    }
  }

  private updateGrenades(
    dt: number,
    worldScene: THREE.Scene,
    colliders: AABB[]
  ): GrenadeDetonationEvent[] {
    const detonations: GrenadeDetonationEvent[] = [];

    for (let i = this.activeGrenades.length - 1; i >= 0; i--) {
      const g = this.activeGrenades[i];
      g.age += dt;
      g.fuse -= dt;

      // Gravity & light air drag
      g.velocity.y -= 15.5 * dt;
      g.velocity.multiplyScalar(1 - 0.12 * dt);

      const r = GRENADE_RADIUS;

      // Move X & bounce off walls
      const nextX = g.position.x + g.velocity.x * dt;
      let hitX = false;
      for (let c = 0; c < colliders.length; c++) {
        const b = colliders[c];
        if (g.position.y + r <= b.minY || g.position.y - r >= b.maxY) continue;
        if (g.position.z + r <= b.minZ || g.position.z - r >= b.maxZ) continue;
        if (nextX + r > b.minX && nextX - r < b.maxX) {
          g.position.x = g.velocity.x > 0 ? b.minX - r - 0.002 : b.maxX + r + 0.002;
          g.velocity.x = -g.velocity.x * 0.46;
          g.velocity.z *= 0.78;
          hitX = true;
          break;
        }
      }
      if (!hitX) g.position.x = nextX;

      // Move Z & bounce off walls
      const nextZ = g.position.z + g.velocity.z * dt;
      let hitZ = false;
      for (let c = 0; c < colliders.length; c++) {
        const b = colliders[c];
        if (g.position.y + r <= b.minY || g.position.y - r >= b.maxY) continue;
        if (g.position.x + r <= b.minX || g.position.x - r >= b.maxX) continue;
        if (nextZ + r > b.minZ && nextZ - r < b.maxZ) {
          g.position.z = g.velocity.z > 0 ? b.minZ - r - 0.002 : b.maxZ + r + 0.002;
          g.velocity.z = -g.velocity.z * 0.46;
          g.velocity.x *= 0.78;
          hitZ = true;
          break;
        }
      }
      if (!hitZ) g.position.z = nextZ;

      // Move Y & bounce off floor/ceiling/crates
      const nextY = g.position.y + g.velocity.y * dt;
      let hitY = false;
      if (nextY <= r) {
        g.position.y = r;
        if (Math.abs(g.velocity.y) < 0.9) {
          g.velocity.y = 0;
          g.velocity.x *= Math.exp(-5.5 * dt);
          g.velocity.z *= Math.exp(-5.5 * dt);
          g.spin.multiplyScalar(Math.exp(-6 * dt));
        } else {
          g.velocity.y = -g.velocity.y * 0.4;
          g.velocity.x *= 0.72;
          g.velocity.z *= 0.72;
        }
        hitY = true;
      } else if (nextY >= 4.5 - r) {
        g.position.y = 4.5 - r;
        g.velocity.y = -Math.abs(g.velocity.y) * 0.4;
        hitY = true;
      } else {
        for (let c = 0; c < colliders.length; c++) {
          const b = colliders[c];
          if (g.position.x + r <= b.minX || g.position.x - r >= b.maxX) continue;
          if (g.position.z + r <= b.minZ || g.position.z - r >= b.maxZ) continue;
          if (nextY + r > b.minY && nextY - r < b.maxY) {
            if (g.velocity.y <= 0) {
              g.position.y = b.maxY + r + 0.002;
              g.velocity.y = Math.abs(g.velocity.y) < 0.9 ? 0 : -g.velocity.y * 0.38;
              g.velocity.x *= 0.72;
              g.velocity.z *= 0.72;
            } else {
              g.position.y = b.minY - r - 0.002;
              g.velocity.y = -g.velocity.y * 0.4;
            }
            hitY = true;
            break;
          }
        }
      }
      if (!hitY) g.position.y = nextY;

      g.mesh.position.copy(g.position);
      g.mesh.rotation.x += g.spin.x * dt;
      g.mesh.rotation.y += g.spin.y * dt;
      g.mesh.rotation.z += g.spin.z * dt;

      // Blink LED faster as detonation nears
      const blinkSpeed = g.fuse < 1.0 ? 28 : g.fuse < 2.0 ? 16 : 9;
      g.ledMat.color.setHex(Math.sin(g.age * blinkSpeed) > 0 ? 0xff2222 : 0x260404);

      if (g.fuse <= 0) {
        detonations.push({
          position: g.position.clone(),
          radius: GRENADE_EXPLOSION_RADIUS,
          damage: GRENADE_EXPLOSION_DAMAGE,
        });
        worldScene.remove(g.mesh);
        disposeObject3D(g.mesh);
        this.activeGrenades.splice(i, 1);
      }
    }

    return detonations;
  }

  private updateMonkeyBombs(
    dt: number,
    worldScene: THREE.Scene,
    colliders: AABB[]
  ): MonkeyBombDetonationEvent[] {
    const detonations: MonkeyBombDetonationEvent[] = [];

    for (let i = this.activeMonkeyBombs.length - 1; i >= 0; i--) {
      const m = this.activeMonkeyBombs[i];
      m.age += dt;
      m.fuse -= dt;

      // Gravity & bounce physics
      m.velocity.y -= 15.5 * dt;
      m.velocity.multiplyScalar(1 - 0.14 * dt);

      const r = MONKEY_RADIUS;

      // Move X & bounce off walls
      const nextX = m.position.x + m.velocity.x * dt;
      let hitX = false;
      for (let c = 0; c < colliders.length; c++) {
        const b = colliders[c];
        if (m.position.y + r <= b.minY || m.position.y - r >= b.maxY) continue;
        if (m.position.z + r <= b.minZ || m.position.z - r >= b.maxZ) continue;
        if (nextX + r > b.minX && nextX - r < b.maxX) {
          m.position.x = m.velocity.x > 0 ? b.minX - r - 0.002 : b.maxX + r + 0.002;
          m.velocity.x = -m.velocity.x * 0.35;
          m.velocity.z *= 0.7;
          hitX = true;
          break;
        }
      }
      if (!hitX) m.position.x = nextX;

      // Move Z & bounce off walls
      const nextZ = m.position.z + m.velocity.z * dt;
      let hitZ = false;
      for (let c = 0; c < colliders.length; c++) {
        const b = colliders[c];
        if (m.position.y + r <= b.minY || m.position.y - r >= b.maxY) continue;
        if (m.position.x + r <= b.minX || m.position.x - r >= b.maxX) continue;
        if (nextZ + r > b.minZ && nextZ - r < b.maxZ) {
          m.position.z = m.velocity.z > 0 ? b.minZ - r - 0.002 : b.maxZ + r + 0.002;
          m.velocity.z = -m.velocity.z * 0.35;
          m.velocity.x *= 0.7;
          hitZ = true;
          break;
        }
      }
      if (!hitZ) m.position.z = nextZ;

      // Move Y & bounce onto floor / surfaces
      const nextY = m.position.y + m.velocity.y * dt;
      let hitY = false;
      if (nextY <= r) {
        m.position.y = r;
        if (Math.abs(m.velocity.y) < 1.1) {
          m.velocity.y = 0;
          m.velocity.x *= Math.exp(-7.5 * dt);
          m.velocity.z *= Math.exp(-7.5 * dt);
        } else {
          m.velocity.y = -m.velocity.y * 0.32;
          m.velocity.x *= 0.65;
          m.velocity.z *= 0.65;
        }
        hitY = true;
      } else if (nextY >= 4.5 - r) {
        m.position.y = 4.5 - r;
        m.velocity.y = -Math.abs(m.velocity.y) * 0.35;
        hitY = true;
      } else {
        for (let c = 0; c < colliders.length; c++) {
          const b = colliders[c];
          if (m.position.x + r <= b.minX || m.position.x - r >= b.maxX) continue;
          if (m.position.z + r <= b.minZ || m.position.z - r >= b.maxZ) continue;
          if (nextY + r > b.minY && nextY - r < b.maxY) {
            if (m.velocity.y <= 0) {
              m.position.y = b.maxY + r + 0.002;
              m.velocity.y = Math.abs(m.velocity.y) < 1.1 ? 0 : -m.velocity.y * 0.3;
              m.velocity.x *= 0.65;
              m.velocity.z *= 0.65;
            } else {
              m.position.y = b.minY - r - 0.002;
              m.velocity.y = -m.velocity.y * 0.35;
            }
            hitY = true;
            break;
          }
        }
      }
      if (!hitY) m.position.y = nextY;

      // Position upright & animate frantic cymbal clapping + playful hopping!
      const frantic = m.fuse < 1.4;
      const clapFreq = frantic ? 22 : 11;
      const clapWave = Math.sin(m.age * clapFreq);
      const hop = Math.abs(Math.sin(m.age * (frantic ? 11 : 5.5))) * 0.045;

      m.mesh.position.set(m.position.x, m.position.y - r + hop, m.position.z);
      m.mesh.rotation.set(0, m.baseYaw + Math.sin(m.age * 3.5) * 0.16, 0);

      // Rock monkey body & clap cymbal arms in rhythm
      m.bodyGroup.rotation.z = clapWave * 0.09;
      if (m.leftArm && m.rightArm) {
        const clapAngle = 0.35 + clapWave * 0.42;
        m.leftArm.rotation.y = clapAngle;
        m.rightArm.rotation.y = -clapAngle;
      }

      // Flash red LED beacon faster as detonation approaches
      const blinkSpeed = m.fuse < 1.2 ? 32 : m.fuse < 2.6 ? 18 : 10;
      m.ledMat.color.setHex(Math.sin(m.age * blinkSpeed) > 0 ? 0xff1e1e : 0x330404);

      if (m.fuse <= 0) {
        detonations.push({
          position: m.position.clone(),
          radius: MONKEY_EXPLOSION_RADIUS,
          damage: MONKEY_EXPLOSION_DAMAGE,
        });
        worldScene.remove(m.mesh);
        disposeObject3D(m.mesh);
        this.activeMonkeyBombs.splice(i, 1);
      }
    }

    return detonations;
  }

  private computeMuzzleWorldPosition(camera: THREE.PerspectiveCamera): THREE.Vector3 {
    if (!this.activeModel) {
      const fwd = new THREE.Vector3();
      camera.getWorldDirection(fwd);
      return camera.getWorldPosition(new THREE.Vector3()).addScaledVector(fwd, 0.65);
    }

    this.viewmodelScene.updateMatrixWorld(true);
    const flashObj =
      this.activeModel.isDual && this.dualLeftShot && this.activeModel.muzzleFlashLeft
        ? this.activeModel.muzzleFlashLeft
        : this.activeModel.muzzleFlash;

    const tipLocal = flashObj.getWorldPosition(new THREE.Vector3());
    const camPos = camera.getWorldPosition(new THREE.Vector3());
    return tipLocal.applyQuaternion(camera.quaternion).add(camPos);
  }

  private randomizeMuzzleFlash(model: BuiltWeaponModel): void {
    const apply = (group: THREE.Group) => {
      group.rotation.z = Math.random() * Math.PI * 2;
      const s = 0.85 + Math.random() * 0.45;
      group.scale.set(s, s, s);
    };
    apply(model.muzzleFlash);
    if (model.muzzleFlashLeft) apply(model.muzzleFlashLeft);
  }

  // ==========================================================================
  // Blender GLB Weapon Viewmodel Builder (with PaP Camo & MuzzlePoint Anchor)
  // ==========================================================================

  private getWeaponFlashColor(id: WeaponId, papTier: 0 | 1 | 2 | 3): number {
    const upgraded = papTier > 0;
    const tierColor = PAP_TIER_COLORS[papTier];
    if (id === 'raygun') {
      return upgraded ? (papTier >= 2 ? tierColor : 0xff2255) : 0x22ff88;
    }
    if (id === 'raygun_mk2') {
      return upgraded ? (papTier >= 2 ? tierColor : 0xff2255) : 0x22c55e;
    }
    if (id === 'wunderwaffe') {
      return upgraded ? tierColor : 0x67e8f9;
    }
    if (id === 'thundergun') {
      return upgraded ? tierColor : 0x38bdf8;
    }
    return upgraded ? tierColor : 0xffc857;
  }

  private buildGlbWeaponModel(
    id: WeaponId,
    papTier: 0 | 1 | 2 | 3,
    template: THREE.Group
  ): BuiltWeaponModel {
    const upgraded = papTier > 0;
    const tierColor = PAP_TIER_COLORS[papTier];
    const tierCamoIntensity = papTier === 3 ? 0.95 : papTier === 2 ? 0.78 : 0.58;
    const tuning = GLB_WEAPON_TUNING[id];
    const root = new THREE.Group();
    const glowMaterials: THREE.MeshStandardMaterial[] = [];
    const glowEntries: GlowEntry[] = [];

    const flashColor = this.getWeaponFlashColor(id, papTier);

    const prepareClone = (
      scale: number,
      flashSize: number
    ): {
      holder: THREE.Group;
      muzzleLocal: THREE.Vector3;
      flash: THREE.Group;
      magMesh?: THREE.Object3D;
      boltMesh?: THREE.Object3D;
    } => {
      const holder = new THREE.Group();
      const clone = cloneModelWithUniqueMaterials(template);
      clone.scale.setScalar(scale);
      holder.add(clone);

      let muzzleNode: THREE.Object3D | null = null;
      let magMesh: THREE.Object3D | undefined;
      let boltMesh: THREE.Object3D | undefined;

      clone.traverse((obj) => {
        obj.userData.sharedGeometry = true;

        if (obj.name === 'MuzzlePoint') {
          muzzleNode = obj;
        }
        if (obj.name === 'Magazine' || obj.name === 'Drum_Magazine') {
          magMesh = obj;
        }
        if (id === 'stakeout' && obj.name === 'Wood_Pump') {
          boltMesh = obj;
        } else if (id === 'm1911' && !upgraded && obj.name === 'Camo_Slide') {
          boltMesh = obj;
        }

        if (!(obj as THREE.Mesh).isMesh) return;
        const mesh = obj as THREE.Mesh;
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];

        for (const rawMat of mats) {
          const mat = rawMat as THREE.MeshStandardMaterial;
          if (!mat || !('isMeshStandardMaterial' in mat)) continue;

          // Pack-a-Punch etched glowing camo tinted by PaP Tier (I cyan, II violet, III molten gold)
          if (upgraded && obj.name.startsWith('Camo_')) {
            mat.map = this.papCamoTex;
            mat.color.setHex(0xffffff);
            mat.emissive = new THREE.Color(tierColor);
            mat.emissiveMap = this.papCamoTex;
            mat.emissiveIntensity = tierCamoIntensity;
            mat.metalness = 0.72 + papTier * 0.04;
            mat.roughness = Math.max(0.18, 0.35 - papTier * 0.04);
            mat.needsUpdate = true;
            glowMaterials.push(mat);
            glowEntries.push({ mat, baseIntensity: tierCamoIntensity });
          }

          // Wonder Weapon & Optic emissive highlights
          if (
            obj.name === 'Glow_Core' ||
            obj.name === 'Glow_Sight' ||
            obj.name === 'Glow_Dial' ||
            obj.name === 'Glow_Reticle' ||
            obj.name.startsWith('Glow_')
          ) {
            if ((id === 'raygun' || id === 'raygun_mk2') && upgraded) {
              const rayCol = papTier >= 2 ? tierColor : 0xff2255;
              mat.color.setHex(rayCol);
              mat.emissive = new THREE.Color(rayCol);
              mat.emissiveIntensity = 2.4 + papTier * 0.25;
              mat.needsUpdate = true;
            } else if ((id === 'thundergun' || id === 'wunderwaffe') && upgraded) {
              mat.color.setHex(tierColor);
              mat.emissive = new THREE.Color(tierColor);
              mat.emissiveIntensity = 2.2 + papTier * 0.25;
              mat.needsUpdate = true;
            } else if (id === 'galil' && upgraded && obj.name === 'Glow_Reticle') {
              mat.color.setHex(tierColor);
              mat.emissive = new THREE.Color(tierColor);
              mat.emissiveIntensity = 2.8;
              mat.needsUpdate = true;
            }
            const baseIntensity = Math.max(1.2, mat.emissiveIntensity || 1.6);
            glowMaterials.push(mat);
            glowEntries.push({ mat, baseIntensity });
          }

          // Keep sniper scope glass cleanly see-through during ADS lift
          if (id === 'l96a1' && obj.name === 'Optic_Lens') {
            mat.transparent = true;
            mat.opacity = 0.24;
            mat.depthWrite = false;
            mat.needsUpdate = true;
          }
        }
      });

      holder.updateMatrixWorld(true);
      const muzzleLocal = new THREE.Vector3(0, 0.02 * scale, -0.45 * scale);
      if (muzzleNode) {
        const found = muzzleNode as THREE.Object3D;
        found.getWorldPosition(muzzleLocal);
        holder.worldToLocal(muzzleLocal);
      }

      const flash = this.createMuzzleFlashGroup(flashColor, flashSize);
      flash.position.copy(muzzleLocal);
      holder.add(flash);

      return { holder, muzzleLocal, flash, magMesh, boltMesh };
    };

    // Dual-Wield Pack-a-Punched Mustang & Sally (two side-by-side m1911.glb clones!)
    if (id === 'm1911' && upgraded) {
      const rightP = prepareClone(1.12, 0.08);
      const leftP = prepareClone(1.12, 0.08);
      const dualHipSpread = 0.175;
      const dualAdsSpread = 0.095;

      rightP.holder.position.set(dualHipSpread, 0, 0);
      leftP.holder.position.set(-dualHipSpread, 0, 0);
      root.add(rightP.holder, leftP.holder);

      return {
        root,
        hipPos: new THREE.Vector3(0, -0.15, -0.34),
        adsPos: new THREE.Vector3(0, -0.1, -0.29),
        muzzleTip: rightP.muzzleLocal.clone().add(new THREE.Vector3(dualHipSpread, 0, 0)),
        muzzleTipLeft: leftP.muzzleLocal.clone().add(new THREE.Vector3(-dualHipSpread, 0, 0)),
        dualRight: rightP.holder,
        dualLeft: leftP.holder,
        dualHipSpread,
        dualAdsSpread,
        glowMaterials,
        glowEntries,
        muzzleFlash: rightP.flash,
        muzzleFlashLeft: leftP.flash,
        flashColor,
        isDual: true,
        isGlb: true,
      };
    }

    const built = prepareClone(tuning.scale, tuning.flashSize);
    root.add(built.holder);

    return {
      root,
      hipPos: new THREE.Vector3(...tuning.hipPos),
      adsPos: new THREE.Vector3(...tuning.adsPos),
      muzzleTip: built.muzzleLocal,
      magMesh: built.magMesh,
      magBasePos: built.magMesh ? built.magMesh.position.clone() : undefined,
      boltMesh: built.boltMesh,
      boltBasePos: built.boltMesh ? built.boltMesh.position.clone() : undefined,
      glowMaterials,
      glowEntries,
      muzzleFlash: built.flash,
      flashColor,
      isGlb: true,
    };
  }

  private buildSniperScopeOverlay(): THREE.Group {
    const group = new THREE.Group();
    group.position.set(0, 0, -0.5);

    const blackMat = new THREE.MeshBasicMaterial({ color: 0x05070a, depthTest: false });
    const hairMat = new THREE.MeshBasicMaterial({ color: 0x0b0f14, depthTest: false });
    const centerDotMat = new THREE.MeshBasicMaterial({ color: 0xff2a3c, depthTest: false });
    const tintMat = new THREE.MeshBasicMaterial({
      color: 0x1e3a5f,
      transparent: true,
      opacity: 0.1,
      depthWrite: false,
      depthTest: false,
    });

    const lensRadius = 0.22;

    // Subtle anti-reflective scope glass tint
    const glass = new THREE.Mesh(new THREE.CircleGeometry(lensRadius, 48), tintMat);
    group.add(glass);

    // Outer blackout scope surround bezel
    const surround = new THREE.Mesh(new THREE.RingGeometry(lensRadius, 1.3, 48), blackMat);
    group.add(surround);

    // Subtle metallic inner ring rim
    const innerRim = new THREE.Mesh(
      new THREE.RingGeometry(lensRadius - 0.006, lensRadius + 0.004, 48),
      new THREE.MeshBasicMaterial({ color: 0x1e293b, depthTest: false })
    );
    group.add(innerRim);

    // Fine mil-dot crosshairs
    const hLine = new THREE.Mesh(new THREE.PlaneGeometry(lensRadius * 2, 0.0018), hairMat);
    hLine.position.z = 0.001;
    group.add(hLine);

    const vLine = new THREE.Mesh(new THREE.PlaneGeometry(0.0018, lensRadius * 2), hairMat);
    vLine.position.z = 0.001;
    group.add(vLine);

    // Thick outer duplex posts
    const postLen = 0.09;
    const postThick = 0.0055;
    const addPost = (w: number, h: number, x: number, y: number) => {
      const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), hairMat);
      p.position.set(x, y, 0.0012);
      group.add(p);
    };
    addPost(postLen, postThick, -lensRadius + postLen * 0.5, 0);
    addPost(postLen, postThick, lensRadius - postLen * 0.5, 0);
    addPost(postThick, postLen, 0, -lensRadius + postLen * 0.5);

    // Mil-dot rangefinder ticks
    for (let i = 1; i <= 3; i++) {
      const off = i * 0.032;
      addPost(0.008, 0.0022, 0, -off);
      addPost(0.008, 0.0022, 0, off);
      addPost(0.0022, 0.008, -off, 0);
      addPost(0.0022, 0.008, off, 0);
    }

    // Illuminated crimson center dot
    const dot = new THREE.Mesh(new THREE.CircleGeometry(0.0032, 12), centerDotMat);
    dot.position.z = 0.002;
    group.add(dot);

    return group;
  }

  // ==========================================================================
  // Procedural 3D Weapon, Knife & Grenade Builders
  // ==========================================================================

  private createMaterials(id: WeaponId, papTier: 0 | 1 | 2 | 3) {
    const upgraded = papTier > 0;
    const accent = WEAPONS[id].colorAccent;
    const papGlowHex = PAP_TIER_COLORS[papTier];
    const receiverIntensity = papTier === 3 ? 0.95 : papTier === 2 ? 0.78 : 0.62;
    const steelIntensity = papTier === 3 ? 0.52 : papTier === 2 ? 0.42 : 0.34;

    const receiver = upgraded
      ? new THREE.MeshStandardMaterial({
          color: 0xcbd5e1,
          map: this.papCamoTex,
          emissive: new THREE.Color(papGlowHex),
          emissiveMap: this.papCamoTex,
          emissiveIntensity: receiverIntensity,
          roughness: Math.max(0.16, 0.28 - papTier * 0.03),
          metalness: 0.82 + papTier * 0.03,
        })
      : new THREE.MeshStandardMaterial({
          color: 0x2c323b,
          roughness: 0.45,
          metalness: 0.78,
        });

    const steel = upgraded
      ? new THREE.MeshStandardMaterial({
          color: 0xe2e8f0,
          map: this.papCamoTex,
          emissive: new THREE.Color(papGlowHex),
          emissiveIntensity: steelIntensity,
          roughness: 0.22,
          metalness: 0.88,
        })
      : new THREE.MeshStandardMaterial({
          color: 0x4b5563,
          roughness: 0.34,
          metalness: 0.86,
        });

    const darkMetal = new THREE.MeshStandardMaterial({
      color: 0x181c22,
      roughness: 0.55,
      metalness: 0.68,
    });

    const wood = new THREE.MeshStandardMaterial({
      color: accent,
      roughness: 0.72,
      metalness: 0.08,
    });

    const glove = new THREE.MeshStandardMaterial({
      color: 0x1f242c,
      roughness: 0.85,
      metalness: 0.05,
    });

    const sleeve = new THREE.MeshStandardMaterial({
      color: 0x2d3748,
      roughness: 0.9,
      metalness: 0.04,
    });

    const sightDot = new THREE.MeshStandardMaterial({
      color: upgraded ? 0xf43f5e : 0x4ade80,
      emissive: new THREE.Color(upgraded ? 0xf43f5e : 0x22c55e),
      emissiveIntensity: 1.4,
      roughness: 0.2,
    });

    const papTrim = new THREE.MeshStandardMaterial({
      color: papGlowHex,
      emissive: new THREE.Color(papGlowHex),
      emissiveIntensity: 1.25,
      roughness: 0.2,
      metalness: 0.4,
    });

    return { receiver, steel, darkMetal, wood, glove, sleeve, sightDot, papTrim, papGlowHex };
  }

  private createMuzzleFlashGroup(color: number, size = 0.09): THREE.Group {
    const group = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    for (let i = 0; i < 4; i++) {
      const fin = new THREE.Mesh(new THREE.ConeGeometry(size * 0.34, size * 1.45, 4), mat);
      fin.rotation.z = (i * Math.PI) / 2 + Math.PI / 4;
      fin.position.set(Math.cos(fin.rotation.z) * size * 0.35, Math.sin(fin.rotation.z) * size * 0.35, 0);
      group.add(fin);
    }

    const forwardSpike = new THREE.Mesh(new THREE.ConeGeometry(size * 0.42, size * 2.1, 5), mat);
    forwardSpike.rotation.x = -Math.PI / 2;
    forwardSpike.position.z = -size * 0.85;
    group.add(forwardSpike);

    const core = new THREE.Mesh(new THREE.SphereGeometry(size * 0.38, 8, 8), coreMat);
    group.add(core);

    group.visible = false;
    return group;
  }

  private addBox(
    parent: THREE.Object3D,
    w: number,
    h: number,
    d: number,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    rx = 0,
    ry = 0,
    rz = 0
  ): THREE.Mesh {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    mesh.position.set(x, y, z);
    mesh.rotation.set(rx, ry, rz);
    parent.add(mesh);
    return mesh;
  }

  private addCyl(
    parent: THREE.Object3D,
    rt: number,
    rb: number,
    len: number,
    segs: number,
    mat: THREE.Material,
    x: number,
    y: number,
    z: number,
    rx = Math.PI / 2,
    ry = 0,
    rz = 0
  ): THREE.Mesh {
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(rt, rb, len, segs), mat);
    mesh.position.set(x, y, z);
    mesh.rotation.set(rx, ry, rz);
    parent.add(mesh);
    return mesh;
  }

  private addGlovedGripHand(
    parent: THREE.Object3D,
    glove: THREE.Material,
    sleeve: THREE.Material,
    x: number,
    y: number,
    z: number,
    side: 1 | -1 = 1
  ): void {
    this.addBox(parent, 0.068, 0.072, 0.088, glove, x, y, z, 0.2, 0, side * -0.1);
    this.addBox(
      parent,
      0.078,
      0.078,
      0.22,
      sleeve,
      x + side * 0.035,
      y - 0.045,
      z + 0.14,
      0.25,
      side * -0.22,
      0
    );
  }

  private addSupportHand(
    parent: THREE.Object3D,
    glove: THREE.Material,
    sleeve: THREE.Material,
    x: number,
    y: number,
    z: number
  ): void {
    this.addBox(parent, 0.072, 0.056, 0.095, glove, x, y, z, 0, 0.18, 0.15);
    this.addBox(parent, 0.076, 0.072, 0.24, sleeve, x - 0.085, y - 0.06, z + 0.15, 0.18, 0.36, 0.1);
  }

  private addIronSights(
    parent: THREE.Object3D,
    mat: THREE.Material,
    dotMat: THREE.Material,
    yTop: number,
    rearZ: number,
    frontZ: number,
    hooded = false
  ): void {
    // Rear notched U-sight
    this.addBox(parent, 0.008, 0.016, 0.012, mat, -0.011, yTop + 0.008, rearZ);
    this.addBox(parent, 0.008, 0.016, 0.012, mat, 0.011, yTop + 0.008, rearZ);
    // Front post + tritium dot
    this.addBox(parent, 0.005, 0.02, 0.008, mat, 0, yTop + 0.01, frontZ);
    this.addBox(parent, 0.006, 0.006, 0.006, dotMat, 0, yTop + 0.017, frontZ + 0.002);
    if (hooded) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.015, 0.0028, 6, 14), mat);
      ring.position.set(0, yTop + 0.014, frontZ);
      parent.add(ring);
    }
  }

  private buildWeaponModel(id: WeaponId, papTier: 0 | 1 | 2 | 3): BuiltWeaponModel {
    const upgraded = papTier > 0;
    const mats = this.createMaterials(id, papTier);
    const root = new THREE.Group();
    const glowMaterials: THREE.MeshStandardMaterial[] = [];
    if (upgraded) glowMaterials.push(mats.papTrim);

    const flashColor = this.getWeaponFlashColor(id, papTier);

    // ------------------------------------------------------------------------
    // 1. M1911 / Mustang & Sally (Dual-Wield Plasma Pistols when PaP'd!)
    // ------------------------------------------------------------------------
    if (id === 'm1911') {
      const buildSinglePistol = (side: 1 | -1) => {
        const g = new THREE.Group();
        // Frame
        this.addBox(g, 0.036, 0.032, 0.21, mats.darkMetal, 0, 0.0, -0.05);
        // Slide (kicks back on shot)
        const slide = new THREE.Group();
        this.addBox(slide, 0.038, 0.036, 0.23, mats.receiver, 0, 0.024, -0.055);
        this.addBox(slide, 0.024, 0.01, 0.05, mats.darkMetal, 0.008, 0.036, -0.04); // ejection port
        if (upgraded) {
          this.addBox(slide, 0.044, 0.009, 0.19, mats.papTrim, 0, 0.024, -0.07);
          // Plasma compensator muzzle
          this.addBox(slide, 0.046, 0.042, 0.055, mats.steel, 0, 0.022, -0.19);
        }
        g.add(slide);
        // Barrel bore
        this.addCyl(g, 0.01, 0.01, 0.06, 10, mats.darkMetal, 0, 0.026, upgraded ? -0.21 : -0.175);
        // Grip & walnut panels
        this.addBox(g, 0.034, 0.115, 0.056, mats.darkMetal, 0, -0.062, 0.032, 0.22);
        this.addBox(g, 0.038, 0.088, 0.044, mats.wood, 0, -0.064, 0.032, 0.22);
        // Trigger guard + hammer
        this.addBox(g, 0.012, 0.032, 0.048, mats.darkMetal, 0, -0.026, -0.02);
        this.addBox(g, 0.012, 0.018, 0.018, mats.steel, 0, 0.034, 0.068, -0.4);
        // Magazine
        const mag = this.addBox(g, 0.024, 0.09, 0.038, mats.steel, 0, -0.075, 0.034, 0.22);
        // Sights
        this.addIronSights(g, mats.darkMetal, mats.sightDot, 0.042, 0.045, upgraded ? -0.19 : -0.16);
        this.addGlovedGripHand(g, mats.glove, mats.sleeve, 0, -0.07, 0.045, side);

        const tip = new THREE.Vector3(0, 0.028, upgraded ? -0.24 : -0.21);
        const flash = this.createMuzzleFlashGroup(flashColor, upgraded ? 0.085 : 0.065);
        flash.position.copy(tip);
        g.add(flash);
        return { g, slide, mag, tip, flash };
      };

      if (upgraded) {
        const rightP = buildSinglePistol(1);
        const leftP = buildSinglePistol(-1);
        rightP.g.position.set(0.21, 0, 0);
        leftP.g.position.set(-0.21, 0, 0);
        root.add(rightP.g, leftP.g);
        return {
          root,
          hipPos: new THREE.Vector3(0, -0.19, -0.36),
          adsPos: new THREE.Vector3(0, -0.12, -0.32),
          muzzleTip: new THREE.Vector3(0.21, 0.028, -0.24),
          muzzleTipLeft: new THREE.Vector3(-0.21, 0.028, -0.24),
          dualRight: rightP.g,
          dualLeft: leftP.g,
          glowMaterials,
          muzzleFlash: rightP.flash,
          muzzleFlashLeft: leftP.flash,
          flashColor,
          isDual: true,
        };
      }

      const p = buildSinglePistol(1);
      root.add(p.g);
      return {
        root,
        hipPos: new THREE.Vector3(0.2, -0.18, -0.36),
        adsPos: new THREE.Vector3(0, -0.058, -0.29),
        muzzleTip: p.tip,
        magMesh: p.mag,
        magBasePos: p.mag.position.clone(),
        boltMesh: p.slide,
        boltBasePos: p.slide.position.clone(),
        glowMaterials,
        muzzleFlash: p.flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 2. M14 / Mnesia
    // ------------------------------------------------------------------------
    if (id === 'm14') {
      // Classic walnut rifle stock & forend
      this.addBox(root, 0.056, 0.064, 0.56, mats.wood, 0, -0.014, -0.08);
      this.addBox(root, 0.052, 0.09, 0.24, mats.wood, 0, -0.048, 0.26, 0.14);
      // Ventilated upper steel receiver & handguard cover
      this.addBox(root, 0.052, 0.042, 0.26, mats.receiver, 0, 0.032, -0.02);
      this.addBox(root, 0.046, 0.026, 0.24, mats.darkMetal, 0, 0.026, -0.25);
      // Bolt carrier
      const bolt = this.addBox(root, 0.03, 0.022, 0.09, mats.steel, 0.015, 0.036, -0.02);
      // Long barrel + flash hider
      this.addCyl(root, 0.013, 0.015, 0.34, 10, mats.steel, 0, 0.022, -0.5);
      this.addCyl(root, 0.018, 0.016, 0.065, 8, mats.darkMetal, 0, 0.022, -0.68);
      // Box magazine
      const mag = this.addBox(root, 0.036, 0.125, 0.072, mats.darkMetal, 0, -0.095, -0.08, -0.06);
      if (upgraded) {
        this.addBox(root, 0.058, 0.008, 0.42, mats.papTrim, 0, 0.036, -0.15);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.053, 0.08, -0.63, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.07, 0.14, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.01, -0.048, -0.24);

      const tip = new THREE.Vector3(0, 0.022, -0.72);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.09);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.21, -0.44),
        adsPos: new THREE.Vector3(0, -0.068, -0.31),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 3. Olympia / Hades (Over-Under Double-Barrel Break-Action Shotgun)
    // ------------------------------------------------------------------------
    if (id === 'olympia') {
      // Rear wooden buttstock & brass breech receiver
      this.addBox(root, 0.054, 0.088, 0.28, mats.wood, 0, -0.042, 0.22, 0.15);
      this.addBox(root, 0.052, 0.062, 0.15, mats.receiver, 0, 0.005, 0.02);

      // Articulated break-action twin barrels group
      const barrelGroup = new THREE.Group();
      barrelGroup.position.set(0, -0.01, -0.05);
      // Over-under double barrels
      this.addCyl(barrelGroup, 0.017, 0.018, 0.56, 12, mats.steel, 0, 0.04, -0.28);
      this.addCyl(barrelGroup, 0.017, 0.018, 0.56, 12, mats.steel, 0, 0.005, -0.28);
      // Ventilated top rib + bead sight
      this.addBox(barrelGroup, 0.014, 0.008, 0.54, mats.darkMetal, 0, 0.059, -0.27);
      this.addBox(barrelGroup, 0.008, 0.009, 0.008, mats.sightDot, 0, 0.066, -0.53);
      // Mahogany forend
      this.addBox(barrelGroup, 0.05, 0.046, 0.24, mats.wood, 0, -0.016, -0.14);
      if (upgraded) {
        this.addBox(barrelGroup, 0.042, 0.007, 0.46, mats.papTrim, 0, 0.023, -0.26);
      }
      root.add(barrelGroup);

      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.065, 0.12, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.01, -0.05, -0.22);

      const tip = new THREE.Vector3(0, 0.03, -0.63);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.12);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.22, -0.44),
        adsPos: new THREE.Vector3(0, -0.056, -0.34),
        muzzleTip: tip,
        breakBarrelGroup: barrelGroup,
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 4. MP40 / The Afterburner
    // ------------------------------------------------------------------------
    if (id === 'mp40') {
      // Iconic tubular upper receiver
      this.addCyl(root, 0.026, 0.026, 0.34, 12, mats.receiver, 0, 0.028, -0.06);
      // Bakelite lower housing & pistol grip
      this.addBox(root, 0.044, 0.042, 0.2, mats.wood, 0, -0.005, 0.01);
      this.addBox(root, 0.036, 0.115, 0.048, mats.darkMetal, 0, -0.068, 0.08, 0.2);
      // Exposed barrel + resting bar underneath
      this.addCyl(root, 0.012, 0.013, 0.24, 10, mats.steel, 0, 0.028, -0.34);
      this.addBox(root, 0.01, 0.024, 0.18, mats.darkMetal, 0, 0.008, -0.32);
      // Charging handle on left side
      const bolt = this.addCyl(root, 0.008, 0.008, 0.032, 8, mats.steel, -0.032, 0.028, -0.03, 0, 0, Math.PI / 2);
      // Iconic straight vertical stick magazine
      const mag = this.addBox(root, 0.028, 0.21, 0.042, mats.darkMetal, 0, -0.11, -0.21);
      // Magwell collar
      this.addBox(root, 0.042, 0.052, 0.058, mats.receiver, 0, -0.012, -0.21);
      if (upgraded) {
        this.addBox(root, 0.058, 0.008, 0.3, mats.papTrim, 0, 0.032, -0.08);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.054, 0.09, -0.44, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.075, 0.09, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.015, -0.07, -0.21);

      const tip = new THREE.Vector3(0, 0.028, -0.47);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.08);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.21, -0.2, -0.4),
        adsPos: new THREE.Vector3(0, -0.068, -0.29),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 5. Stakeout / Raid (Pump-Action Shotgun)
    // ------------------------------------------------------------------------
    if (id === 'stakeout') {
      // Heavy receiver + wooden grip/stock
      this.addBox(root, 0.056, 0.074, 0.22, mats.receiver, 0, 0.012, 0.0);
      this.addBox(root, 0.048, 0.085, 0.25, mats.wood, 0, -0.045, 0.21, 0.18);
      // Long cylindrical barrel + underbarrel tube magazine
      this.addCyl(root, 0.018, 0.019, 0.54, 12, mats.steel, 0, 0.036, -0.36);
      this.addCyl(root, 0.016, 0.016, 0.44, 10, mats.darkMetal, 0, -0.002, -0.31);
      // Grooved wooden pump slide (animates backward & forward after each shot!)
      const pump = new THREE.Group();
      this.addCyl(pump, 0.028, 0.028, 0.19, 10, mats.wood, 0, -0.004, -0.3);
      this.addSupportHand(pump, mats.glove, mats.sleeve, -0.01, -0.042, -0.3);
      root.add(pump);
      // Top rib & orange bead sight
      this.addBox(root, 0.016, 0.008, 0.52, mats.darkMetal, 0, 0.056, -0.35);
      this.addBox(root, 0.009, 0.01, 0.01, mats.sightDot, 0, 0.064, -0.61);
      if (upgraded) {
        this.addBox(root, 0.062, 0.008, 0.24, mats.papTrim, 0, 0.025, -0.02);
      }
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.065, 0.13, 1);

      const tip = new THREE.Vector3(0, 0.036, -0.65);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.13);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.22, -0.43),
        adsPos: new THREE.Vector3(0, -0.066, -0.32),
        muzzleTip: tip,
        boltMesh: pump,
        boltBasePos: pump.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 6. AK-74u / AK-74fu2
    // ------------------------------------------------------------------------
    if (id === 'ak74u') {
      // Compact stamped AK receiver & angled dust cover
      this.addBox(root, 0.052, 0.068, 0.26, mats.receiver, 0, 0.012, -0.01);
      this.addBox(root, 0.044, 0.024, 0.22, mats.steel, 0, 0.05, 0.0);
      // Compact ribbed wooden handguard
      this.addBox(root, 0.054, 0.058, 0.16, mats.wood, 0, 0.014, -0.22);
      // Barrel + iconic flared krinkov muzzle booster
      this.addCyl(root, 0.013, 0.013, 0.12, 10, mats.darkMetal, 0, 0.024, -0.35);
      this.addCyl(root, 0.022, 0.014, 0.075, 10, mats.steel, 0, 0.024, -0.43);
      // Pistol grip
      this.addBox(root, 0.036, 0.11, 0.048, mats.wood, 0, -0.065, 0.08, 0.22);
      // Charging handle
      const bolt = this.addBox(root, 0.032, 0.014, 0.055, mats.steel, 0.024, 0.03, -0.06);
      // Curved banana magazine (two angled segments)
      const mag = new THREE.Group();
      this.addBox(mag, 0.034, 0.12, 0.064, mats.wood, 0, -0.075, -0.1, -0.16);
      this.addBox(mag, 0.033, 0.11, 0.062, mats.wood, 0, -0.17, -0.135, -0.38);
      root.add(mag);
      if (upgraded) {
        this.addBox(root, 0.058, 0.008, 0.28, mats.papTrim, 0, 0.042, -0.04);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.062, 0.08, -0.34, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.07, 0.09, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.01, -0.035, -0.22);

      const tip = new THREE.Vector3(0, 0.024, -0.48);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.09);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.21, -0.41),
        adsPos: new THREE.Vector3(0, -0.078, -0.29),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 7. STG-44 / Spatz-447+
    // ------------------------------------------------------------------------
    if (id === 'stg44') {
      // Stamped long receiver + ventilated barrel jacket
      this.addBox(root, 0.05, 0.068, 0.34, mats.receiver, 0, 0.014, -0.03);
      this.addBox(root, 0.044, 0.052, 0.24, mats.steel, 0, 0.016, -0.31);
      // Gas tube above barrel + protruding barrel tip
      this.addCyl(root, 0.012, 0.012, 0.26, 8, mats.darkMetal, 0, 0.048, -0.34);
      this.addCyl(root, 0.013, 0.013, 0.2, 10, mats.darkMetal, 0, 0.02, -0.52);
      // Angled wooden stock & pistol grip
      this.addBox(root, 0.048, 0.092, 0.25, mats.wood, 0, -0.025, 0.24, 0.1);
      this.addBox(root, 0.036, 0.11, 0.048, mats.darkMetal, 0, -0.065, 0.09, 0.24);
      // Bolt handle
      const bolt = this.addBox(root, 0.03, 0.014, 0.045, mats.steel, -0.026, 0.032, -0.08);
      // Long curved magazine
      const mag = new THREE.Group();
      this.addBox(mag, 0.032, 0.14, 0.06, mats.darkMetal, 0, -0.085, -0.14, -0.15);
      this.addBox(mag, 0.031, 0.12, 0.058, mats.darkMetal, 0, -0.195, -0.175, -0.35);
      root.add(mag);
      if (upgraded) {
        this.addBox(root, 0.055, 0.008, 0.44, mats.papTrim, 0, 0.048, -0.14);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.056, 0.06, -0.52, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.072, 0.1, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.01, -0.038, -0.28);

      const tip = new THREE.Vector3(0, 0.02, -0.63);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.095);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.21, -0.44),
        adsPos: new THREE.Vector3(0, -0.072, -0.31),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 8. RPK / R115 Resonator (Heavy LMG with Drum Magazine & Bipod)
    // ------------------------------------------------------------------------
    if (id === 'rpk') {
      // Heavy elongated receiver + wooden handguard & heavy clubfoot stock
      this.addBox(root, 0.064, 0.078, 0.34, mats.receiver, 0, 0.015, -0.03);
      this.addBox(root, 0.06, 0.062, 0.24, mats.wood, 0, 0.014, -0.3);
      this.addBox(root, 0.056, 0.105, 0.26, mats.wood, 0, -0.022, 0.24, 0.08);
      this.addBox(root, 0.038, 0.115, 0.05, mats.darkMetal, 0, -0.072, 0.09, 0.22);
      // Heavy long barrel + gas tube + folded bipod legs
      this.addCyl(root, 0.016, 0.017, 0.44, 10, mats.steel, 0, 0.026, -0.58);
      this.addCyl(root, 0.012, 0.012, 0.24, 8, mats.darkMetal, 0, 0.052, -0.4);
      this.addCyl(root, 0.008, 0.008, 0.28, 6, mats.darkMetal, -0.026, -0.012, -0.56);
      this.addCyl(root, 0.008, 0.008, 0.28, 6, mats.darkMetal, 0.026, -0.012, -0.56);
      // Charging handle
      const bolt = this.addBox(root, 0.034, 0.016, 0.06, mats.steel, 0.032, 0.034, -0.06);
      // Iconic circular Drum Magazine!
      const mag = new THREE.Group();
      this.addCyl(mag, 0.088, 0.088, 0.076, 18, mats.darkMetal, 0, -0.115, -0.14);
      this.addCyl(mag, 0.062, 0.062, 0.082, 16, mats.steel, 0, -0.115, -0.14);
      if (upgraded) {
        this.addCyl(mag, 0.032, 0.032, 0.086, 12, mats.papTrim, 0, -0.115, -0.14);
      }
      root.add(mag);
      if (upgraded) {
        this.addBox(root, 0.068, 0.009, 0.42, mats.papTrim, 0, 0.056, -0.12);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.062, 0.07, -0.74, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.075, 0.1, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.02, -0.045, -0.32);

      const tip = new THREE.Vector3(0, 0.026, -0.81);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.11);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.24, -0.23, -0.46),
        adsPos: new THREE.Vector3(0, -0.078, -0.33),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 9. Galil / Lamentation (Tactical AR with Glowing Reflex Red-Dot Sight!)
    // ------------------------------------------------------------------------
    if (id === 'galil') {
      // Sleek matte tactical receiver & rail handguard
      this.addBox(root, 0.054, 0.068, 0.32, mats.receiver, 0, 0.012, -0.02);
      this.addBox(root, 0.052, 0.056, 0.25, mats.darkMetal, 0, 0.014, -0.29);
      // Picatinny top rail
      this.addBox(root, 0.028, 0.012, 0.48, mats.darkMetal, 0, 0.052, -0.14);
      // Barrel & tactical suppressor-style muzzle brake
      this.addCyl(root, 0.013, 0.014, 0.26, 10, mats.steel, 0, 0.022, -0.52);
      this.addCyl(root, 0.018, 0.018, 0.07, 10, mats.darkMetal, 0, 0.022, -0.66);
      // Folding tubular stock & ergonomic grip
      this.addBox(root, 0.038, 0.018, 0.24, mats.steel, 0, 0.01, 0.22);
      this.addBox(root, 0.036, 0.112, 0.048, mats.darkMetal, 0, -0.068, 0.08, 0.22);
      // Charging handle
      const bolt = this.addBox(root, 0.032, 0.014, 0.05, mats.steel, 0.026, 0.038, -0.05);
      // Tactical mag
      const mag = this.addBox(root, 0.034, 0.18, 0.062, mats.darkMetal, 0, -0.11, -0.13, -0.14);
      // Open-frame Reflex Sight with glowing reticle dot!
      this.addBox(root, 0.042, 0.012, 0.075, mats.darkMetal, 0, 0.062, -0.03);
      this.addBox(root, 0.006, 0.042, 0.012, mats.darkMetal, -0.02, 0.086, -0.045);
      this.addBox(root, 0.006, 0.042, 0.012, mats.darkMetal, 0.02, 0.086, -0.045);
      this.addBox(root, 0.046, 0.006, 0.012, mats.darkMetal, 0, 0.106, -0.045);
      const lensMat = new THREE.MeshBasicMaterial({
        color: upgraded ? 0x60a5fa : 0x38bdf8,
        transparent: true,
        opacity: 0.16,
      });
      this.addBox(root, 0.036, 0.036, 0.003, lensMat, 0, 0.086, -0.045);
      const dotMat = new THREE.MeshBasicMaterial({ color: upgraded ? 0xff2266 : 0x22ff66 });
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0036, 8, 8), dotMat);
      dot.position.set(0, 0.086, -0.044);
      root.add(dot);
      if (upgraded) {
        this.addBox(root, 0.058, 0.008, 0.44, mats.papTrim, 0, 0.034, -0.15);
      }
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.075, 0.09, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.01, -0.038, -0.29);

      const tip = new THREE.Vector3(0, 0.022, -0.71);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.095);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.21, -0.43),
        adsPos: new THREE.Vector3(0, -0.086, -0.28),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 10. L96A1 / L115 Isolator (Olive Sniper Chassis + Telescopic Scope)
    // ------------------------------------------------------------------------
    if (id === 'l96a1') {
      // Olive thumbhole polymer sniper body
      this.addBox(root, 0.056, 0.066, 0.56, mats.wood, 0, -0.005, -0.08);
      this.addBox(root, 0.052, 0.095, 0.28, mats.wood, 0, -0.024, 0.25);
      this.addBox(root, 0.052, 0.042, 0.26, mats.receiver, 0, 0.038, -0.03);
      // Heavy free-floating sniper barrel + rectangular muzzle brake
      this.addCyl(root, 0.015, 0.018, 0.58, 12, mats.steel, 0, 0.036, -0.56);
      this.addBox(root, 0.036, 0.03, 0.085, mats.darkMetal, 0, 0.036, -0.87);
      // Bolt action handle
      const bolt = new THREE.Group();
      this.addCyl(bolt, 0.007, 0.007, 0.048, 8, mats.steel, 0.042, 0.035, 0.02, 0, 0, Math.PI / 2);
      const knob = new THREE.Mesh(new THREE.SphereGeometry(0.013, 8, 8), mats.darkMetal);
      knob.position.set(0.066, 0.032, 0.02);
      bolt.add(knob);
      root.add(bolt);
      // Detachable sniper mag
      const mag = this.addBox(root, 0.036, 0.095, 0.075, mats.darkMetal, 0, -0.072, -0.09);
      // Dual scope rings & telescopic sniper scope!
      this.addBox(root, 0.028, 0.04, 0.018, mats.darkMetal, 0, 0.072, 0.02);
      this.addBox(root, 0.028, 0.04, 0.018, mats.darkMetal, 0, 0.072, -0.14);
      this.addCyl(root, 0.024, 0.024, 0.26, 14, mats.darkMetal, 0, 0.098, -0.06);
      this.addCyl(root, 0.033, 0.024, 0.09, 14, mats.darkMetal, 0, 0.098, -0.22); // objective bell
      this.addCyl(root, 0.028, 0.024, 0.07, 14, mats.darkMetal, 0, 0.098, 0.09); // ocular bell
      const scopeLens = new THREE.Mesh(
        new THREE.CircleGeometry(0.024, 16),
        new THREE.MeshBasicMaterial({
          color: upgraded ? 0x38bdf8 : 0x93c5fd,
          transparent: true,
          opacity: 0.22,
        })
      );
      scopeLens.position.set(0, 0.098, 0.126);
      root.add(scopeLens);
      // Crisp glowing scope reticle ring
      const retRing = new THREE.Mesh(
        new THREE.RingGeometry(0.021, 0.024, 20),
        new THREE.MeshBasicMaterial({ color: upgraded ? 0xf43f5e : 0x38bdf8, side: THREE.DoubleSide })
      );
      retRing.position.set(0, 0.098, 0.127);
      root.add(retRing);
      if (upgraded) {
        this.addBox(root, 0.062, 0.008, 0.48, mats.papTrim, 0, 0.022, -0.15);
      }
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.065, 0.13, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.01, -0.045, -0.28);

      const tip = new THREE.Vector3(0, 0.036, -0.92);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.13);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.24, -0.22, -0.45),
        adsPos: new THREE.Vector3(0, -0.098, -0.22),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 11. Ray Gun / Porter's X2 Ray Gun (Iconic Retro Wonder Weapon!)
    // ------------------------------------------------------------------------
    if (id === 'raygun') {
      const plasmaHex = upgraded ? (papTier >= 2 ? mats.papGlowHex : 0xf43f5e) : 0x10b981;
      const rayBodyMat = upgraded
        ? new THREE.MeshStandardMaterial({
            color: 0x9f1239,
            map: this.papCamoTex,
            emissive: new THREE.Color(mats.papGlowHex),
            emissiveIntensity: 0.45 + papTier * 0.14,
            roughness: 0.22,
            metalness: 0.82,
          })
        : new THREE.MeshStandardMaterial({
            color: 0xb91c1c,
            roughness: 0.28,
            metalness: 0.72,
          });

      const plasmaMat = new THREE.MeshStandardMaterial({
        color: plasmaHex,
        emissive: new THREE.Color(plasmaHex),
        emissiveIntensity: 1.5,
        roughness: 0.15,
        metalness: 0.2,
      });
      glowMaterials.push(plasmaMat);

      // Tapered retro cylindrical barrel body
      this.addCyl(root, 0.022, 0.046, 0.36, 16, rayBodyMat, 0, 0.02, -0.14);
      // 3 iconic stepped retro cooling fins/ribs along barrel!
      for (let i = 0; i < 3; i++) {
        const radius = 0.056 - i * 0.011;
        const z = -0.09 - i * 0.072;
        const fin = new THREE.Mesh(new THREE.TorusGeometry(radius, 0.008, 8, 20), mats.steel);
        fin.position.set(0, 0.02, z);
        root.add(fin);
      }
      // Glowing spherical plasma muzzle emitter!
      const emitter = new THREE.Mesh(new THREE.SphereGeometry(0.026, 14, 14), plasmaMat);
      emitter.position.set(0, 0.02, -0.34);
      root.add(emitter);
      // Rotating glowing plasma core canister on top/rear!
      const spinCore = new THREE.Group();
      spinCore.position.set(0, 0.052, -0.02);
      this.addCyl(spinCore, 0.02, 0.02, 0.095, 12, plasmaMat, 0, 0, 0);
      this.addBox(spinCore, 0.046, 0.008, 0.08, mats.steel, 0, 0, 0);
      this.addBox(spinCore, 0.008, 0.046, 0.08, mats.steel, 0, 0, 0);
      root.add(spinCore);
      // Twin side energy battery cells (magMesh)
      const mag = new THREE.Group();
      this.addCyl(mag, 0.013, 0.013, 0.11, 10, plasmaMat, -0.046, 0.01, -0.02);
      this.addCyl(mag, 0.013, 0.013, 0.11, 10, plasmaMat, 0.046, 0.01, -0.02);
      root.add(mag);
      // Iconic retro circular iron ring sight with glowing center pip!
      const ringSight = new THREE.Mesh(new THREE.TorusGeometry(0.028, 0.004, 8, 24), mats.steel);
      ringSight.position.set(0, 0.092, -0.09);
      root.add(ringSight);
      const pip = new THREE.Mesh(new THREE.SphereGeometry(0.0055, 8, 8), plasmaMat);
      pip.position.set(0, 0.092, -0.09);
      root.add(pip);
      // Curved retro pistol grip
      this.addBox(root, 0.04, 0.12, 0.054, mats.darkMetal, 0, -0.058, 0.05, 0.28);
      this.addBox(root, 0.044, 0.085, 0.042, rayBodyMat, 0, -0.06, 0.052, 0.28);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.07, 0.065, 1);

      const tip = new THREE.Vector3(0, 0.02, -0.37);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.12);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.21, -0.19, -0.37),
        adsPos: new THREE.Vector3(0, -0.092, -0.29),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        spinCore,
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 11b. PPSh-41 / The Reaper (Soviet Drum-Mag Rapid-Fire SMG)
    // ------------------------------------------------------------------------
    if (id === 'ppsh41') {
      // Russian birch wooden stock & forebody
      this.addBox(root, 0.052, 0.068, 0.34, mats.wood, 0, -0.012, 0.02);
      this.addBox(root, 0.048, 0.092, 0.24, mats.wood, 0, -0.045, 0.24, 0.14);
      // Stamped steel upper receiver + perforated cylindrical barrel shroud
      this.addBox(root, 0.046, 0.048, 0.22, mats.receiver, 0, 0.028, 0.0);
      this.addCyl(root, 0.023, 0.024, 0.36, 12, mats.steel, 0, 0.032, -0.28);
      for (let i = 0; i < 4; i++) {
        const vent = new THREE.Mesh(
          new THREE.TorusGeometry(0.0245, 0.0032, 6, 14),
          mats.darkMetal
        );
        vent.position.set(0, 0.032, -0.16 - i * 0.07);
        root.add(vent);
      }
      // Slanted muzzle compensator
      this.addBox(root, 0.034, 0.042, 0.055, mats.darkMetal, 0, 0.03, -0.47, 0.18);
      // Side charging bolt
      const bolt = this.addBox(root, 0.028, 0.014, 0.044, mats.steel, 0.028, 0.036, -0.03);
      // Iconic 71-round circular Drum Magazine!
      const mag = new THREE.Group();
      this.addCyl(mag, 0.095, 0.095, 0.064, 20, mats.darkMetal, 0, -0.105, -0.16);
      this.addCyl(mag, 0.068, 0.068, 0.068, 16, mats.steel, 0, -0.105, -0.16);
      if (upgraded) {
        this.addCyl(mag, 0.034, 0.034, 0.072, 12, mats.papTrim, 0, -0.105, -0.16);
      }
      root.add(mag);
      if (upgraded) {
        this.addBox(root, 0.052, 0.008, 0.36, mats.papTrim, 0, 0.054, -0.14);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.056, 0.06, -0.44, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.068, 0.12, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.02, -0.052, -0.24);

      const tip = new THREE.Vector3(0, 0.032, -0.52);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.09);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.21, -0.2, -0.42),
        adsPos: new THREE.Vector3(0, -0.07, -0.29),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 11c. MG42 / Barracuda FU-A11 (Hitler's Buzzsaw Heavy Belt-Fed LMG)
    // ------------------------------------------------------------------------
    if (id === 'mg42') {
      // Heavy stamped steel receiver & top hinged feed tray
      this.addBox(root, 0.068, 0.078, 0.36, mats.receiver, 0, 0.015, -0.02);
      this.addBox(root, 0.058, 0.018, 0.24, mats.steel, 0, 0.06, -0.05);
      // Iconic square ventilated barrel shroud + flared conical booster muzzle!
      this.addBox(root, 0.056, 0.058, 0.44, mats.steel, 0, 0.024, -0.4);
      for (let i = 0; i < 5; i++) {
        this.addBox(root, 0.06, 0.02, 0.038, mats.darkMetal, 0, 0.024, -0.24 - i * 0.075);
      }
      this.addCyl(root, 0.028, 0.017, 0.11, 10, mats.darkMetal, 0, 0.024, -0.67);
      // Folded heavy bipod legs underneath shroud
      this.addCyl(root, 0.008, 0.008, 0.32, 6, mats.darkMetal, -0.032, -0.016, -0.46);
      this.addCyl(root, 0.008, 0.008, 0.32, 6, mats.darkMetal, 0.032, -0.016, -0.46);
      // Wooden wedge stock & pistol grip
      this.addBox(root, 0.052, 0.098, 0.26, mats.wood, 0, -0.016, 0.26, 0.06);
      this.addBox(root, 0.038, 0.115, 0.05, mats.darkMetal, 0, -0.072, 0.08, 0.2);
      // Side charging handle
      const bolt = this.addBox(root, 0.036, 0.018, 0.055, mats.steel, 0.042, 0.028, -0.04);
      // Left-mounted 125-round assault ammo drum & brass belt feed
      const mag = new THREE.Group();
      this.addCyl(mag, 0.072, 0.072, 0.09, 16, mats.darkMetal, -0.092, -0.025, -0.1, 0, 0, Math.PI / 2);
      this.addBox(mag, 0.06, 0.018, 0.048, mats.wood, -0.048, 0.028, -0.1);
      if (upgraded) {
        this.addCyl(mag, 0.036, 0.036, 0.096, 12, mats.papTrim, -0.092, -0.025, -0.1, 0, 0, Math.PI / 2);
      }
      root.add(mag);
      if (upgraded) {
        this.addBox(root, 0.072, 0.009, 0.52, mats.papTrim, 0, 0.058, -0.2);
      }
      this.addIronSights(root, mats.darkMetal, mats.sightDot, 0.069, 0.05, -0.58, true);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.076, 0.09, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.035, -0.048, -0.32);

      const tip = new THREE.Vector3(0, 0.024, -0.74);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.125);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.24, -0.23, -0.46),
        adsPos: new THREE.Vector3(0, -0.082, -0.33),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        boltMesh: bolt,
        boltBasePos: bolt.position.clone(),
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 11d. Ray Gun Mark II / Porter's Mark II Ray Gun (3-Round Burst Plasma Carbine)
    // ------------------------------------------------------------------------
    if (id === 'raygun_mk2') {
      const mk2Hex = upgraded ? (papTier >= 2 ? mats.papGlowHex : 0xff2255) : 0x22c55e;
      const mk2BodyMat = upgraded
        ? new THREE.MeshStandardMaterial({
            color: 0x3b0764,
            map: this.papCamoTex,
            emissive: new THREE.Color(mats.papGlowHex),
            emissiveIntensity: 0.45 + papTier * 0.12,
            roughness: 0.22,
            metalness: 0.84,
          })
        : new THREE.MeshStandardMaterial({
            color: 0x1e293b,
            roughness: 0.3,
            metalness: 0.78,
          });
      const mk2TrimMat = new THREE.MeshStandardMaterial({
        color: 0xb91c1c,
        roughness: 0.32,
        metalness: 0.65,
      });
      const plasmaMat = new THREE.MeshStandardMaterial({
        color: mk2Hex,
        emissive: new THREE.Color(mk2Hex),
        emissiveIntensity: 1.75,
        roughness: 0.15,
        metalness: 0.2,
      });
      glowMaterials.push(plasmaMat);

      // Sleek angular sci-fi bullpup-carbine receiver & twin rail barrels
      this.addBox(root, 0.056, 0.068, 0.36, mk2BodyMat, 0, 0.015, -0.08);
      this.addBox(root, 0.062, 0.022, 0.28, mk2TrimMat, 0, 0.048, -0.09);
      // Twin forward plasma accelerator rails + central glowing energy conduit
      this.addBox(root, 0.014, 0.036, 0.28, mats.steel, -0.024, 0.024, -0.34);
      this.addBox(root, 0.014, 0.036, 0.28, mats.steel, 0.024, 0.024, -0.34);
      this.addCyl(root, 0.013, 0.015, 0.3, 10, plasmaMat, 0, 0.024, -0.35);
      // 3 signature glowing plasma cooling fins along spine
      for (let i = 0; i < 3; i++) {
        this.addBox(root, 0.072, 0.012, 0.018, plasmaMat, 0, 0.055, -0.22 - i * 0.062);
      }
      // Rotating mini plasma dynamo core
      const spinCore = new THREE.Group();
      spinCore.position.set(0, 0.024, -0.18);
      this.addCyl(spinCore, 0.024, 0.024, 0.05, 10, plasmaMat, 0, 0, 0);
      this.addBox(spinCore, 0.052, 0.008, 0.04, mats.steel, 0, 0, 0);
      root.add(spinCore);
      // Side battery cell mag
      const mag = new THREE.Group();
      this.addBox(mag, 0.022, 0.09, 0.055, mats.darkMetal, -0.042, -0.02, -0.06, 0, 0, 0.2);
      this.addBox(mag, 0.012, 0.075, 0.026, plasmaMat, -0.052, -0.02, -0.06, 0, 0, 0.2);
      root.add(mag);
      // Holographic emerald reflex ring sight
      const holoRing = new THREE.Mesh(new THREE.TorusGeometry(0.026, 0.004, 8, 20), mats.darkMetal);
      holoRing.position.set(0, 0.092, -0.04);
      root.add(holoRing);
      const holoDot = new THREE.Mesh(new THREE.SphereGeometry(0.005, 8, 8), plasmaMat);
      holoDot.position.set(0, 0.092, -0.04);
      root.add(holoDot);
      // Grip & hands
      this.addBox(root, 0.038, 0.115, 0.052, mats.darkMetal, 0, -0.062, 0.06, 0.22);
      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.07, 0.075, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.015, -0.042, -0.22);

      const tip = new THREE.Vector3(0, 0.024, -0.5);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.11);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.21, -0.2, -0.4),
        adsPos: new THREE.Vector3(0, -0.092, -0.28),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        spinCore,
        glowMaterials,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 11e. Wunderwaffe DG-2 / DG-3 JZ (Group 935 Chain-Lightning Tesla Rifle!)
    // ------------------------------------------------------------------------
    if (id === 'wunderwaffe') {
      const arcHex = upgraded ? mats.papGlowHex : 0x67e8f9;
      const copperMat = new THREE.MeshStandardMaterial({
        color: 0xb45309,
        roughness: 0.34,
        metalness: 0.85,
      });
      const arcMat = new THREE.MeshStandardMaterial({
        color: arcHex,
        emissive: new THREE.Color(arcHex),
        emissiveIntensity: 1.8,
        roughness: 0.12,
        metalness: 0.15,
      });
      glowMaterials.push(arcMat);

      // Vintage German wooden rifle chassis & heavy brass/steel Tesla receiver
      this.addBox(root, 0.06, 0.068, 0.44, mats.wood, 0, -0.018, -0.04);
      this.addBox(root, 0.054, 0.096, 0.25, mats.wood, 0, -0.048, 0.24, 0.14);
      this.addBox(root, 0.066, 0.064, 0.3, mats.receiver, 0, 0.028, -0.04);
      // Heavy copper-wound Tesla induction barrel
      this.addCyl(root, 0.024, 0.028, 0.46, 12, mats.steel, 0, 0.032, -0.38);
      for (let i = 0; i < 4; i++) {
        const coil = new THREE.Mesh(new THREE.TorusGeometry(0.042, 0.009, 8, 18), copperMat);
        coil.position.set(0, 0.032, -0.24 - i * 0.088);
        root.add(coil);
      }
      // Twin front arc prongs + glowing central electric emitter orb!
      this.addBox(root, 0.012, 0.014, 0.14, copperMat, -0.034, 0.032, -0.64);
      this.addBox(root, 0.012, 0.014, 0.14, copperMat, 0.034, 0.032, -0.64);
      const orb = new THREE.Mesh(new THREE.SphereGeometry(0.024, 12, 12), arcMat);
      orb.position.set(0, 0.032, -0.64);
      root.add(orb);

      // 3 iconic glowing top vacuum-tube glass bulbs wired to ammoBars!
      const ammoBars: THREE.MeshStandardMaterial[] = [];
      for (let i = 0; i < 3; i++) {
        const bulbMat = new THREE.MeshStandardMaterial({
          color: arcHex,
          emissive: new THREE.Color(arcHex),
          emissiveIntensity: 1.6,
          roughness: 0.15,
        });
        ammoBars.push(bulbMat);
        const zOff = -0.02 - i * 0.068;
        this.addCyl(root, 0.015, 0.015, 0.062, 10, bulbMat, 0, 0.088, zOff, 0, 0, 0);
        this.addCyl(root, 0.018, 0.018, 0.014, 10, copperMat, 0, 0.062, zOff, 0, 0, 0);
      }

      // Side-mounted vacuum power cassette (magMesh drops during reload)
      const mag = new THREE.Group();
      this.addBox(mag, 0.03, 0.06, 0.13, mats.darkMetal, -0.048, 0.035, -0.09);
      this.addCyl(mag, 0.014, 0.014, 0.11, 8, arcMat, -0.064, 0.035, -0.09);
      root.add(mag);

      // Spinning rear voltage dynamo
      const spinCore = new THREE.Group();
      spinCore.position.set(0.046, 0.03, -0.06);
      this.addCyl(spinCore, 0.022, 0.022, 0.018, 12, copperMat, 0, 0, 0, 0, 0, Math.PI / 2);
      this.addBox(spinCore, 0.022, 0.044, 0.008, arcMat, 0, 0, 0);
      root.add(spinCore);

      // Glowing iron sight ring
      const sightRing = new THREE.Mesh(new THREE.TorusGeometry(0.022, 0.004, 8, 18), copperMat);
      sightRing.position.set(0, 0.108, -0.58);
      root.add(sightRing);

      this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.072, 0.12, 1);
      this.addSupportHand(root, mats.glove, mats.sleeve, -0.018, -0.048, -0.26);

      const tip = new THREE.Vector3(0, 0.032, -0.7);
      const flash = this.createMuzzleFlashGroup(flashColor, 0.16);
      flash.position.copy(tip);
      root.add(flash);

      return {
        root,
        hipPos: new THREE.Vector3(0.22, -0.21, -0.44),
        adsPos: new THREE.Vector3(0, -0.108, -0.32),
        muzzleTip: tip,
        magMesh: mag,
        magBasePos: mag.position.clone(),
        spinCore,
        glowMaterials,
        ammoBars,
        muzzleFlash: flash,
        flashColor,
      };
    }

    // ------------------------------------------------------------------------
    // 12. Thundergun / Zeus Cannon (Massive Air-Cannon Wonder Weapon!)
    // ------------------------------------------------------------------------
    const ventHex = upgraded ? mats.papGlowHex : 0x38bdf8;
    const ventMat = new THREE.MeshStandardMaterial({
      color: ventHex,
      emissive: new THREE.Color(ventHex),
      emissiveIntensity: 1.4,
      roughness: 0.2,
    });
    glowMaterials.push(ventMat);

    // Massive oversized cylindrical turbine housing
    this.addCyl(root, 0.092, 0.096, 0.48, 16, mats.receiver, 0, 0.01, -0.16);
    // Flared wide blast nozzle mouth!
    this.addCyl(root, 0.118, 0.088, 0.16, 16, mats.steel, 0, 0.01, -0.47);
    this.addCyl(root, 0.096, 0.096, 0.04, 16, mats.darkMetal, 0, 0.01, -0.54);
    // Glowing inner plasma turbine core visible inside mouth
    const nozzleCore = new THREE.Mesh(new THREE.CircleGeometry(0.082, 16), ventMat);
    nozzleCore.position.set(0, 0.01, -0.552);
    nozzleCore.rotation.y = Math.PI;
    root.add(nozzleCore);

    // 4 radial pressurized power cells around the barrel (magMesh drops during reload!)
    const mag = new THREE.Group();
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2 + Math.PI / 4;
      const cx = Math.cos(a) * 0.098;
      const cy = 0.01 + Math.sin(a) * 0.098;
      this.addCyl(mag, 0.022, 0.022, 0.28, 10, mats.darkMetal, cx, cy, -0.2);
      this.addCyl(mag, 0.016, 0.016, 0.18, 8, ventMat, cx * 1.04, cy, -0.2);
    }
    root.add(mag);

    // Heavy top carry handle + rear left pressure gauge with live glowing ammo indicator bars!
    this.addBox(root, 0.036, 0.018, 0.28, mats.darkMetal, 0, 0.135, -0.14);
    this.addBox(root, 0.034, 0.042, 0.028, mats.darkMetal, 0, 0.11, -0.02);
    this.addBox(root, 0.034, 0.042, 0.028, mats.darkMetal, 0, 0.11, -0.26);

    const ammoBars: THREE.MeshStandardMaterial[] = [];
    this.addBox(root, 0.022, 0.052, 0.095, mats.darkMetal, -0.088, 0.07, 0.02);
    const barCount = upgraded ? 4 : 2;
    for (let i = 0; i < barCount; i++) {
      const barMat = new THREE.MeshStandardMaterial({
        color: ventHex,
        emissive: new THREE.Color(ventHex),
        emissiveIntensity: 1.5,
      });
      ammoBars.push(barMat);
      const zOff = 0.048 - i * (0.068 / (barCount - 1));
      this.addBox(root, 0.012, 0.028, 0.012, barMat, -0.098, 0.07, zOff);
    }

    // Heavy grips
    this.addBox(root, 0.044, 0.125, 0.056, mats.darkMetal, 0, -0.115, 0.05, 0.22);
    this.addGlovedGripHand(root, mats.glove, mats.sleeve, 0, -0.12, 0.065, 1);
    this.addSupportHand(root, mats.glove, mats.sleeve, -0.08, -0.06, -0.22);

    const tip = new THREE.Vector3(0, 0.01, -0.57);
    const flash = this.createMuzzleFlashGroup(flashColor, 0.2);
    flash.position.copy(tip);
    root.add(flash);

    return {
      root,
      hipPos: new THREE.Vector3(0.25, -0.24, -0.45),
      adsPos: new THREE.Vector3(0.08, -0.17, -0.39),
      muzzleTip: tip,
      magMesh: mag,
      magBasePos: mag.position.clone(),
      glowMaterials,
      ammoBars,
      muzzleFlash: flash,
      flashColor,
    };
  }

  private buildKnifeMesh(): THREE.Group {
    const g = new THREE.Group();
    const handleMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.82 });
    const guardMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.4, metalness: 0.8 });
    const bladeMat = new THREE.MeshStandardMaterial({
      color: 0xdbeafe,
      roughness: 0.18,
      metalness: 0.94,
    });
    const gloveMat = new THREE.MeshStandardMaterial({ color: 0x1f242c, roughness: 0.88 });

    // Handle & crossguard
    this.addBox(g, 0.028, 0.11, 0.036, handleMat, 0, -0.05, 0);
    this.addBox(g, 0.068, 0.014, 0.026, guardMat, 0, 0.01, 0);
    // Tapered metallic combat blade
    this.addBox(g, 0.034, 0.19, 0.008, bladeMat, 0, 0.11, 0);
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.02, 0.075, 4), bladeMat);
    tip.position.set(0, 0.242, 0);
    tip.scale.set(0.9, 1, 0.25);
    g.add(tip);
    // Hand wrapping grip
    this.addBox(g, 0.062, 0.085, 0.07, gloveMat, 0, -0.06, 0.015);
    return g;
  }

  private buildHeldGrenadeMesh(): { group: THREE.Group; ledMat: THREE.MeshBasicMaterial } {
    const group = new THREE.Group();
    const built = this.buildWorldGrenadeMesh();
    built.group.scale.setScalar(0.85);
    group.add(built.group);

    const gloveMat = new THREE.MeshStandardMaterial({ color: 0x1f242c, roughness: 0.86 });
    this.addBox(group, 0.075, 0.075, 0.08, gloveMat, 0.01, -0.055, 0.02);
    return { group, ledMat: built.ledMat };
  }

  private buildWorldGrenadeMesh(): { group: THREE.Group; ledMat: THREE.MeshBasicMaterial } {
    const group = new THREE.Group();
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x3f6212,
      roughness: 0.62,
      metalness: 0.22,
    });
    const capMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.35,
      metalness: 0.85,
    });
    const ledMat = new THREE.MeshBasicMaterial({ color: 0xff2222 });

    const body = new THREE.Mesh(new THREE.OctahedronGeometry(0.078, 1), bodyMat);
    body.scale.set(0.92, 1.15, 0.92);
    group.add(body);

    const band = new THREE.Mesh(new THREE.TorusGeometry(0.072, 0.008, 6, 14), bodyMat);
    band.rotation.x = Math.PI / 2;
    group.add(band);

    this.addCyl(group, 0.024, 0.028, 0.042, 8, capMat, 0, 0.095, 0, 0, 0, 0);
    // Spoon lever
    this.addBox(group, 0.018, 0.085, 0.012, capMat, 0.045, 0.065, 0, 0, 0, -0.22);
    // Blinking red LED beacon
    const led = new THREE.Mesh(new THREE.SphereGeometry(0.02, 8, 8), ledMat);
    led.position.set(0, 0.118, 0);
    group.add(led);

    return { group, ledMat };
  }

  private buildWorldMonkeyBombMesh(): {
    group: THREE.Group;
    bodyGroup: THREE.Object3D;
    ledMat: THREE.MeshBasicMaterial;
    leftArm?: THREE.Object3D;
    rightArm?: THREE.Object3D;
  } {
    const group = new THREE.Group();
    const bodyGroup = new THREE.Group();
    group.add(bodyGroup);

    const ledMat = new THREE.MeshBasicMaterial({ color: 0xff1e1e });

    // Use Blender GLB prop if available, otherwise procedural cymbal-clapping Monkey Bomb
    const glbMonkey = this.assets?.props.monkey_bomb;
    if (glbMonkey) {
      const clone = cloneModelWithUniqueMaterials(glbMonkey);
      clone.traverse((o) => {
        o.userData.sharedGeometry = true;
      });
      bodyGroup.add(clone);

      const led = new THREE.Mesh(new THREE.SphereGeometry(0.032, 10, 10), ledMat);
      led.position.set(0, 0.42, 0);
      bodyGroup.add(led);
      return { group, bodyGroup, ledMat };
    }

    const furMat = new THREE.MeshStandardMaterial({ color: 0x5c3a21, roughness: 0.85 });
    const faceMat = new THREE.MeshStandardMaterial({ color: 0xd6b08c, roughness: 0.78 });
    const fezMat = new THREE.MeshStandardMaterial({ color: 0xb91c1c, roughness: 0.6 });
    const cymbalMat = new THREE.MeshStandardMaterial({
      color: 0xfacc15,
      roughness: 0.25,
      metalness: 0.9,
    });
    const tntMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.55 });
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x09090b });

    // Sitting furry body & little legs
    this.addBox(bodyGroup, 0.16, 0.18, 0.13, furMat, 0, 0.13, 0);
    this.addBox(bodyGroup, 0.055, 0.06, 0.11, furMat, -0.05, 0.035, 0.06);
    this.addBox(bodyGroup, 0.055, 0.06, 0.11, furMat, 0.05, 0.035, 0.06);

    // Round head, ears, snout & manic eyes
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.088, 12, 12), furMat);
    head.position.set(0, 0.285, 0.01);
    bodyGroup.add(head);

    const snout = new THREE.Mesh(new THREE.SphereGeometry(0.055, 10, 10), faceMat);
    snout.scale.set(1.15, 0.85, 0.85);
    snout.position.set(0, 0.268, 0.072);
    bodyGroup.add(snout);

    this.addCyl(bodyGroup, 0.028, 0.028, 0.018, 8, faceMat, -0.088, 0.29, 0.01, 0, 0, Math.PI / 2);
    this.addCyl(bodyGroup, 0.028, 0.028, 0.018, 8, faceMat, 0.088, 0.29, 0.01, 0, 0, Math.PI / 2);

    const leftEye = new THREE.Mesh(new THREE.SphereGeometry(0.018, 8, 8), eyeMat);
    leftEye.position.set(-0.03, 0.305, 0.082);
    bodyGroup.add(leftEye);
    const rightEye = new THREE.Mesh(new THREE.SphereGeometry(0.018, 8, 8), eyeMat);
    rightEye.position.set(0.03, 0.305, 0.082);
    bodyGroup.add(rightEye);

    const leftPupil = new THREE.Mesh(new THREE.SphereGeometry(0.009, 6, 6), pupilMat);
    leftPupil.position.set(-0.03, 0.305, 0.096);
    bodyGroup.add(leftPupil);
    const rightPupil = new THREE.Mesh(new THREE.SphereGeometry(0.009, 6, 6), pupilMat);
    rightPupil.position.set(0.03, 0.305, 0.096);
    bodyGroup.add(rightPupil);

    // Classic red fez hat + flashing red detonator LED beacon
    this.addCyl(bodyGroup, 0.038, 0.052, 0.068, 10, fezMat, 0, 0.39, 0.005, 0, 0, 0);
    const led = new THREE.Mesh(new THREE.SphereGeometry(0.026, 8, 8), ledMat);
    led.position.set(0, 0.44, 0.005);
    bodyGroup.add(led);

    // Dynamite pack strapped to back
    this.addCyl(bodyGroup, 0.02, 0.02, 0.13, 8, tntMat, -0.022, 0.15, -0.082, 0, 0, 0);
    this.addCyl(bodyGroup, 0.02, 0.02, 0.13, 8, tntMat, 0.022, 0.15, -0.082, 0, 0, 0);

    // Articulated clapping arms holding brass cymbals!
    const leftArm = new THREE.Group();
    leftArm.position.set(-0.09, 0.175, 0.03);
    this.addBox(leftArm, 0.045, 0.045, 0.13, furMat, -0.01, 0, 0.055);
    this.addCyl(leftArm, 0.062, 0.062, 0.01, 14, cymbalMat, 0.015, 0, 0.13, 0, 0, Math.PI / 2);
    bodyGroup.add(leftArm);

    const rightArm = new THREE.Group();
    rightArm.position.set(0.09, 0.175, 0.03);
    this.addBox(rightArm, 0.045, 0.045, 0.13, furMat, 0.01, 0, 0.055);
    this.addCyl(rightArm, 0.062, 0.062, 0.01, 14, cymbalMat, -0.015, 0, 0.13, 0, 0, Math.PI / 2);
    bodyGroup.add(rightArm);

    return { group, bodyGroup, ledMat, leftArm, rightArm };
  }
}
