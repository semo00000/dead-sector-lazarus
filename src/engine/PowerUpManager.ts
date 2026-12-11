import * as THREE from 'three';
import type {
  ActivePowerUp,
  AnnouncementEvent,
  IAudioEngine,
  PowerUpEntity,
  PowerUpType,
} from '../types';

export interface PowerUpEffectCallbacks {
  onMaxAmmo(): void;
  onNuke(): void;
  onCarpenter(): void;
  onFireSaleStart(): void;
  onFireSaleEnd(): void;
  onAnnounce(ev: AnnouncementEvent): void;
  onAwardPoints(pts: number, label: string): void;
}

const MAX_DROPS_PER_ROUND = 4;
const BASE_DROP_CHANCE = 0.09;
const MIN_DROP_INTERVAL = 4.0;
const DROP_LIFETIME = 25.0;
const TIMED_POWERUP_DURATION = 30.0;
const PICKUP_RADIUS = 1.85;
const BASE_HOVER_Y = 1.08;
const AURA_LIGHT_POOL_SIZE = 1;

const DROP_WEIGHTS: Record<PowerUpType, number> = {
  max_ammo: 1.0,
  insta_kill: 1.0,
  double_points: 1.0,
  nuke: 0.9,
  carpenter: 0.85,
  fire_sale: 0.7,
};

function createAuraTexture(): THREE.Texture {
  if (typeof document === 'undefined') {
    const data = new Uint8Array([120, 255, 140, 255]);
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
    const c = size * 0.5;
    const grad = ctx.createRadialGradient(c, c, 2, c, c, c);
    grad.addColorStop(0.0, 'rgba(220, 255, 190, 0.95)');
    grad.addColorStop(0.3, 'rgba(85, 255, 115, 0.55)');
    grad.addColorStop(0.68, 'rgba(30, 200, 75, 0.18)');
    grad.addColorStop(1.0, 'rgba(10, 120, 40, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createFireSaleTagTexture(): THREE.Texture {
  if (typeof document === 'undefined') {
    const data = new Uint8Array([230, 184, 48, 255]);
    const tex = new THREE.DataTexture(data, 1, 1);
    tex.needsUpdate = true;
    return tex;
  }
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#e6b830';
    ctx.fillRect(0, 0, 128, 128);
    ctx.strokeStyle = '#7a4b00';
    ctx.lineWidth = 8;
    ctx.strokeRect(8, 8, 112, 112);

    ctx.fillStyle = '#3b1c00';
    ctx.font = 'bold 34px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('SALE', 64, 46);
    ctx.font = 'bold 38px sans-serif';
    ctx.fillStyle = '#a81212';
    ctx.fillText('10¢', 64, 88);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

export class PowerUpManager {
  public drops: PowerUpEntity[] = [];
  public activeTimers: Map<PowerUpType, ActivePowerUp> = new Map();

  private readonly scene: THREE.Scene;
  private readonly root: THREE.Group;
  private readonly auraLights: THREE.PointLight[] = [];

  private readonly auraTexture: THREE.Texture;
  private readonly fireSaleTagTexture: THREE.Texture;
  private readonly goldMat: THREE.MeshStandardMaterial;
  private readonly goldAccentMat: THREE.MeshStandardMaterial;
  private readonly darkRecessMat: THREE.MeshStandardMaterial;
  private readonly woodGoldMat: THREE.MeshStandardMaterial;
  private readonly greenGlowRingMat: THREE.MeshBasicMaterial;
  private readonly fireSaleFaceMat: THREE.MeshStandardMaterial;

  private nextId = 1;
  private elapsedTime = 0;
  private dropsThisRound = 0;
  private timeSinceLastDrop = MIN_DROP_INTERVAL;
  private lastRandomType: PowerUpType | null = null;

  constructor(scene: THREE.Scene) {
    this.scene = scene;
    this.root = new THREE.Group();
    this.root.name = 'powerups_root';
    this.scene.add(this.root);

    this.auraTexture = createAuraTexture();
    this.fireSaleTagTexture = createFireSaleTagTexture();

    this.goldMat = new THREE.MeshStandardMaterial({
      color: 0xffd54f,
      emissive: 0xd99b18,
      emissiveIntensity: 0.72,
      metalness: 0.85,
      roughness: 0.22,
    });
    this.goldAccentMat = new THREE.MeshStandardMaterial({
      color: 0xffe88c,
      emissive: 0x6bff78,
      emissiveIntensity: 0.35,
      metalness: 0.9,
      roughness: 0.18,
    });
    this.darkRecessMat = new THREE.MeshStandardMaterial({
      color: 0x162412,
      emissive: 0x1a7a26,
      emissiveIntensity: 0.45,
      roughness: 0.6,
      metalness: 0.2,
    });
    this.woodGoldMat = new THREE.MeshStandardMaterial({
      color: 0xc98b34,
      emissive: 0x6e4308,
      emissiveIntensity: 0.45,
      metalness: 0.4,
      roughness: 0.45,
    });
    this.greenGlowRingMat = new THREE.MeshBasicMaterial({
      color: 0x5eff7b,
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.fireSaleFaceMat = new THREE.MeshStandardMaterial({
      map: this.fireSaleTagTexture,
      emissive: 0xc99612,
      emissiveIntensity: 0.55,
      metalness: 0.55,
      roughness: 0.3,
    });

    // Fixed small pool of aura lights to avoid dynamic shader recompilation
    for (let i = 0; i < AURA_LIGHT_POOL_SIZE; i++) {
      const light = new THREE.PointLight(0x5dff7a, 0, 9.5, 1.8);
      light.position.set(0, -50, 0);
      this.root.add(light);
      this.auraLights.push(light);
    }
  }

  public reset(): void {
    for (const drop of this.drops) {
      this.removeDropMesh(drop);
    }
    this.drops = [];
    this.activeTimers.clear();
    this.dropsThisRound = 0;
    this.timeSinceLastDrop = MIN_DROP_INTERVAL;
    this.lastRandomType = null;
    this.elapsedTime = 0;
    for (const light of this.auraLights) {
      light.intensity = 0;
      light.position.set(0, -50, 0);
    }
  }

  public onNewRound(): void {
    this.dropsThisRound = 0;
  }

  public maybeDrop(
    position: THREE.Vector3,
    forceType?: PowerUpType,
    barriersDamaged = false
  ): PowerUpEntity | null {
    let type: PowerUpType;

    if (forceType) {
      type = forceType;
    } else {
      if (this.dropsThisRound >= MAX_DROPS_PER_ROUND) return null;
      if (this.timeSinceLastDrop < MIN_DROP_INTERVAL) return null;
      if (Math.random() >= BASE_DROP_CHANCE) return null;

      type = this.pickWeightedType(barriersDamaged);
      this.dropsThisRound++;
      this.timeSinceLastDrop = 0;
      this.lastRandomType = type;
    }

    const spawnPos = new THREE.Vector3(position.x, BASE_HOVER_Y, position.z);
    // Avoid exact overlap with an existing drop
    for (const existing of this.drops) {
      const dx = spawnPos.x - existing.position.x;
      const dz = spawnPos.z - existing.position.z;
      if (dx * dx + dz * dz < 1.0) {
        const angle = Math.random() * Math.PI * 2;
        spawnPos.x += Math.cos(angle) * 1.1;
        spawnPos.z += Math.sin(angle) * 1.1;
      }
    }

    const mesh = this.buildPowerUpMesh(type);
    mesh.position.copy(spawnPos);
    this.root.add(mesh);

    const entity: PowerUpEntity = {
      id: this.nextId++,
      type,
      position: spawnPos,
      remainingTime: DROP_LIFETIME,
      maxTime: DROP_LIFETIME,
      mesh,
    };
    this.drops.push(entity);
    return entity;
  }

  private pickWeightedType(barriersDamaged: boolean): PowerUpType {
    const candidates: PowerUpType[] = [
      'max_ammo',
      'insta_kill',
      'double_points',
      'nuke',
      'fire_sale',
    ];
    if (barriersDamaged) {
      candidates.push('carpenter');
    }

    // Strongly reduce back-to-back duplicates
    let totalWeight = 0;
    const weights = candidates.map((t) => {
      const base = DROP_WEIGHTS[t];
      const w = t === this.lastRandomType ? base * 0.2 : base;
      totalWeight += w;
      return w;
    });

    let roll = Math.random() * totalWeight;
    for (let i = 0; i < candidates.length; i++) {
      roll -= weights[i];
      if (roll <= 0) return candidates[i];
    }
    return candidates[0];
  }

  private buildPowerUpMesh(type: PowerUpType): THREE.Group {
    const group = new THREE.Group();
    const iconGroup = new THREE.Group();
    iconGroup.name = 'icon';

    switch (type) {
      case 'max_ammo':
        this.buildAmmoCrateIcon(iconGroup);
        break;
      case 'insta_kill':
        this.buildSkullIcon(iconGroup);
        break;
      case 'double_points':
        this.buildDoublePointsIcon(iconGroup);
        break;
      case 'nuke':
        this.buildNukeIcon(iconGroup);
        break;
      case 'carpenter':
        this.buildCarpenterIcon(iconGroup);
        break;
      case 'fire_sale':
        this.buildFireSaleIcon(iconGroup);
        break;
    }
    group.add(iconGroup);

    // Classic glowing emerald-gold aura sprite
    const auraMat = new THREE.SpriteMaterial({
      map: this.auraTexture,
      color: 0x7aff8b,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const aura = new THREE.Sprite(auraMat);
    aura.name = 'aura';
    aura.scale.set(1.75, 1.75, 1);
    group.add(aura);

    // Subtle glowing floor beacon ring beneath hover icon
    const groundRing = new THREE.Mesh(
      new THREE.RingGeometry(0.32, 0.56, 20),
      this.greenGlowRingMat
    );
    groundRing.name = 'ground_ring';
    groundRing.rotation.x = -Math.PI * 0.5;
    groundRing.position.y = -(BASE_HOVER_Y - 0.05);
    group.add(groundRing);

    return group;
  }

  private buildAmmoCrateIcon(parent: THREE.Group): void {
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.36, 0.34), this.goldMat);
    parent.add(body);

    const lid = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.08, 0.38), this.goldAccentMat);
    lid.position.y = 0.2;
    parent.add(lid);

    // Side clasps
    const claspGeo = new THREE.BoxGeometry(0.06, 0.14, 0.39);
    const claspL = new THREE.Mesh(claspGeo, this.darkRecessMat);
    claspL.position.set(-0.2, 0.12, 0);
    const claspR = new THREE.Mesh(claspGeo, this.darkRecessMat);
    claspR.position.set(0.2, 0.12, 0);
    parent.add(claspL, claspR);

    // Carrying handle on top
    const handleBar = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.04, 0.05), this.goldAccentMat);
    handleBar.position.y = 0.31;
    const postGeo = new THREE.BoxGeometry(0.04, 0.08, 0.05);
    const postL = new THREE.Mesh(postGeo, this.goldAccentMat);
    postL.position.set(-0.1, 0.26, 0);
    const postR = new THREE.Mesh(postGeo, this.goldAccentMat);
    postR.position.set(0.1, 0.26, 0);
    parent.add(handleBar, postL, postR);

    // Row of 3 miniature brass rounds embossed on front/back
    const bulletGeo = new THREE.CylinderGeometry(0.025, 0.025, 0.18, 6);
    for (let i = -1; i <= 1; i++) {
      const bFront = new THREE.Mesh(bulletGeo, this.goldAccentMat);
      bFront.position.set(i * 0.09, -0.02, 0.18);
      const bBack = new THREE.Mesh(bulletGeo, this.goldAccentMat);
      bBack.position.set(i * 0.09, -0.02, -0.18);
      parent.add(bFront, bBack);
    }
  }

  private buildSkullIcon(parent: THREE.Group): void {
    const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.25, 14, 12), this.goldMat);
    cranium.scale.set(0.95, 1.05, 1.05);
    cranium.position.y = 0.1;
    parent.add(cranium);

    const cheeks = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.16, 0.3), this.goldMat);
    cheeks.position.set(0, -0.05, 0.05);
    parent.add(cheeks);

    const jaw = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.16, 0.24), this.goldAccentMat);
    jaw.position.set(0, -0.18, 0.06);
    parent.add(jaw);

    // Glowing dark eye sockets
    const eyeGeo = new THREE.SphereGeometry(0.068, 8, 8);
    const eyeL = new THREE.Mesh(eyeGeo, this.darkRecessMat);
    eyeL.position.set(-0.09, 0.04, 0.21);
    const eyeR = new THREE.Mesh(eyeGeo, this.darkRecessMat);
    eyeR.position.set(0.09, 0.04, 0.21);
    parent.add(eyeL, eyeR);

    // Nose cavity
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.04, 0.09, 4), this.darkRecessMat);
    nose.position.set(0, -0.05, 0.22);
    parent.add(nose);

    // Teeth grooves
    const toothGeo = new THREE.BoxGeometry(0.02, 0.08, 0.04);
    for (let i = -2; i <= 2; i++) {
      const groove = new THREE.Mesh(toothGeo, this.darkRecessMat);
      groove.position.set(i * 0.042, -0.18, 0.18);
      parent.add(groove);
    }
  }

  private buildDoublePointsIcon(parent: THREE.Group): void {
    // 3D "2" on left side (x around -0.22)
    const d = 0.085;
    const t = 0.075;
    const w = 0.28;
    const x2 = -0.21;

    const topBar = new THREE.Mesh(new THREE.BoxGeometry(w, t, d), this.goldMat);
    topBar.position.set(x2, 0.24, 0);
    const upperRight = new THREE.Mesh(new THREE.BoxGeometry(t, 0.22, d), this.goldMat);
    upperRight.position.set(x2 + w * 0.5 - t * 0.5, 0.12, 0);
    const midBar = new THREE.Mesh(new THREE.BoxGeometry(w, t, d), this.goldAccentMat);
    midBar.position.set(x2, 0.0, 0);
    const lowerLeft = new THREE.Mesh(new THREE.BoxGeometry(t, 0.22, d), this.goldMat);
    lowerLeft.position.set(x2 - w * 0.5 + t * 0.5, -0.12, 0);
    const botBar = new THREE.Mesh(new THREE.BoxGeometry(w, t, d), this.goldMat);
    botBar.position.set(x2, -0.24, 0);
    parent.add(topBar, upperRight, midBar, lowerLeft, botBar);

    // 3D "X" on right side (x around +0.21)
    const xPos = 0.22;
    const diagGeo = new THREE.BoxGeometry(0.085, 0.62, d);
    const diagA = new THREE.Mesh(diagGeo, this.goldAccentMat);
    diagA.position.set(xPos, 0, 0);
    diagA.rotation.z = 0.56;
    const diagB = new THREE.Mesh(diagGeo, this.goldAccentMat);
    diagB.position.set(xPos, 0, 0);
    diagB.rotation.z = -0.56;
    parent.add(diagA, diagB);
  }

  private buildNukeIcon(parent: THREE.Group): void {
    // Classic Fat Man atomic bomb tilted slightly nose-down
    const bomb = new THREE.Group();
    bomb.rotation.z = -0.52;

    const core = new THREE.Mesh(new THREE.SphereGeometry(0.24, 14, 12), this.goldMat);
    core.scale.set(1.0, 1.35, 1.0);
    bomb.add(core);

    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.11, 10, 8), this.goldAccentMat);
    nose.position.y = -0.3;
    bomb.add(nose);

    const tailCone = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.2, 0.24, 10), this.goldMat);
    tailCone.position.y = 0.34;
    bomb.add(tailCone);

    // 4 stabilizer fins + tail shroud ring
    const finGeo = new THREE.BoxGeometry(0.36, 0.18, 0.03);
    const finA = new THREE.Mesh(finGeo, this.goldAccentMat);
    finA.position.y = 0.42;
    const finB = new THREE.Mesh(finGeo, this.goldAccentMat);
    finB.position.y = 0.42;
    finB.rotation.y = Math.PI * 0.5;
    bomb.add(finA, finB);

    const tailRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.18, 0.025, 6, 16),
      this.goldAccentMat
    );
    tailRing.rotation.x = Math.PI * 0.5;
    tailRing.position.y = 0.46;
    bomb.add(tailRing);

    parent.add(bomb);
  }

  private buildCarpenterIcon(parent: THREE.Group): void {
    const hammer = new THREE.Group();
    hammer.rotation.z = -0.45;

    const handle = new THREE.Mesh(
      new THREE.CylinderGeometry(0.042, 0.052, 0.66, 8),
      this.woodGoldMat
    );
    handle.position.y = -0.06;
    hammer.add(handle);

    // Heavy hammer head
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.14, 0.14), this.goldMat);
    head.position.set(0.03, 0.24, 0);
    hammer.add(head);

    // Striking face cylinder
    const face = new THREE.Mesh(
      new THREE.CylinderGeometry(0.08, 0.075, 0.11, 10),
      this.goldAccentMat
    );
    face.rotation.z = Math.PI * 0.5;
    face.position.set(0.24, 0.24, 0);
    hammer.add(face);

    // Curved split claw
    const clawGeo = new THREE.BoxGeometry(0.18, 0.05, 0.045);
    const clawL = new THREE.Mesh(clawGeo, this.goldAccentMat);
    clawL.position.set(-0.22, 0.2, 0.04);
    clawL.rotation.z = 0.58;
    const clawR = new THREE.Mesh(clawGeo, this.goldAccentMat);
    clawR.position.set(-0.22, 0.2, -0.04);
    clawR.rotation.z = 0.58;
    hammer.add(clawL, clawR);

    parent.add(hammer);
  }

  private buildFireSaleIcon(parent: THREE.Group): void {
    const tag = new THREE.Group();
    tag.rotation.z = 0.18;

    const body = new THREE.Mesh(
      new THREE.BoxGeometry(0.46, 0.54, 0.06),
      [
        this.goldMat,
        this.goldMat,
        this.goldMat,
        this.goldMat,
        this.fireSaleFaceMat,
        this.fireSaleFaceMat,
      ]
    );
    body.position.y = -0.04;
    tag.add(body);

    const topCap = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.12, 0.06), this.goldAccentMat);
    topCap.position.y = 0.28;
    tag.add(topCap);

    // Hanging eyelet ring
    const eyelet = new THREE.Mesh(
      new THREE.TorusGeometry(0.07, 0.018, 6, 12),
      this.goldAccentMat
    );
    eyelet.position.y = 0.37;
    tag.add(eyelet);

    parent.add(tag);
  }

  private removeDropMesh(drop: PowerUpEntity): void {
    this.root.remove(drop.mesh);
    drop.mesh.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
      } else if (obj instanceof THREE.Sprite) {
        obj.material.dispose();
      }
    });
  }

  public dispose(): void {
    this.reset();
    this.auraTexture.dispose();
    this.fireSaleTagTexture.dispose();
    this.goldMat.dispose();
    this.goldAccentMat.dispose();
    this.darkRecessMat.dispose();
    this.woodGoldMat.dispose();
    this.greenGlowRingMat.dispose();
    this.fireSaleFaceMat.dispose();
    this.scene.remove(this.root);
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    callbacks: PowerUpEffectCallbacks,
    audio: IAudioEngine,
    extraPickupPositions?: readonly THREE.Vector3[]
  ): void {
    const step = Math.min(dt, 0.1);
    if (step <= 0) return;

    this.elapsedTime += step;
    this.timeSinceLastDrop += step;

    // Tick active timed power-ups
    for (const [type, active] of this.activeTimers.entries()) {
      active.remaining -= step;
      if (active.remaining <= 0) {
        this.activeTimers.delete(type);
        if (type === 'fire_sale') {
          callbacks.onFireSaleEnd();
        }
      }
    }

    // Update world drops: hover, spin, blink, despawn, and pickup check
    for (let i = this.drops.length - 1; i >= 0; i--) {
      const drop = this.drops[i];
      drop.remainingTime -= step;

      if (drop.remainingTime <= 0) {
        this.removeDropMesh(drop);
        this.drops.splice(i, 1);
        continue;
      }

      // Hover & spin animation
      const bob = Math.sin(this.elapsedTime * 3.0 + drop.id * 1.7) * 0.15;
      drop.position.y = BASE_HOVER_Y + bob;
      drop.mesh.position.copy(drop.position);

      const icon = drop.mesh.getObjectByName('icon');
      if (icon) {
        icon.rotation.y += step * 2.0;
      }
      const aura = drop.mesh.getObjectByName('aura');
      if (aura) {
        const pulse = 1.65 + Math.sin(this.elapsedTime * 5.2 + drop.id) * 0.2;
        aura.scale.set(pulse, pulse, 1);
      }
      const groundRing = drop.mesh.getObjectByName('ground_ring');
      if (groundRing) {
        groundRing.position.y = -(drop.position.y - 0.05);
        groundRing.rotation.z += step * 1.1;
      }

      // Blink warning before despawn: steady under 8s, rapid under 3s
      if (drop.remainingTime <= 3.0) {
        drop.mesh.visible = Math.floor(drop.remainingTime * 14) % 2 === 0;
      } else if (drop.remainingTime <= 8.0) {
        drop.mesh.visible = Math.floor(drop.remainingTime * 5) % 2 === 0;
      } else {
        drop.mesh.visible = true;
      }

      // Pickup distance check (horizontal radius + generous vertical tolerance across player/squad)
      let pickedUp = false;
      const pickupSq = PICKUP_RADIUS * PICKUP_RADIUS;
      if (extraPickupPositions && extraPickupPositions.length > 0) {
        for (let pi = 0; pi < extraPickupPositions.length; pi++) {
          const p = extraPickupPositions[pi];
          const dx = p.x - drop.position.x;
          const dz = p.z - drop.position.z;
          if (dx * dx + dz * dz <= pickupSq && Math.abs(p.y - (BASE_HOVER_Y - 1.0)) < 2.4) {
            pickedUp = true;
            break;
          }
        }
      } else {
        const dx = playerPos.x - drop.position.x;
        const dz = playerPos.z - drop.position.z;
        if (dx * dx + dz * dz <= pickupSq && Math.abs(playerPos.y - (BASE_HOVER_Y - 1.0)) < 2.4) {
          pickedUp = true;
        }
      }
      if (pickedUp) {
        const pickedType = drop.type;
        this.removeDropMesh(drop);
        this.drops.splice(i, 1);
        this.triggerPowerUp(pickedType, callbacks, audio);
      }
    }

    // Sync single pooled aura PointLight to the closest visible drop to the player
    let closestDrop: PowerUpEntity | null = null;
    let closestDistSq = Infinity;
    for (let i = 0; i < this.drops.length; i++) {
      const drop = this.drops[i];
      if (!drop.mesh.visible) continue;
      const dx = drop.position.x - playerPos.x;
      const dz = drop.position.z - playerPos.z;
      const distSq = dx * dx + dz * dz;
      if (distSq < closestDistSq) {
        closestDistSq = distSq;
        closestDrop = drop;
      }
    }

    for (let i = 0; i < this.auraLights.length; i++) {
      const light = this.auraLights[i];
      if (i === 0 && closestDrop) {
        light.position.set(closestDrop.position.x, closestDrop.position.y, closestDrop.position.z);
        light.intensity = 14.0 + Math.sin(this.elapsedTime * 5.0 + closestDrop.id) * 2.5;
      } else {
        light.intensity = 0;
        light.position.set(0, -50, 0);
      }
    }
  }

  private triggerPowerUp(
    type: PowerUpType,
    callbacks: PowerUpEffectCallbacks,
    audio: IAudioEngine
  ): void {
    audio.playPowerUp(type);

    switch (type) {
      case 'max_ammo':
        callbacks.onMaxAmmo();
        callbacks.onAnnounce({
          title: 'MAX AMMO!',
          subtitle: 'All Weapons & Grenades Refilled',
          accent: 'gold',
          duration: 3.0,
        });
        break;

      case 'insta_kill':
        this.activeTimers.set('insta_kill', {
          type: 'insta_kill',
          remaining: TIMED_POWERUP_DURATION,
          duration: TIMED_POWERUP_DURATION,
        });
        callbacks.onAnnounce({
          title: 'INSTA-KILL!',
          subtitle: 'One-Hit Kills Active — 30s',
          accent: 'blood',
          duration: 3.0,
        });
        break;

      case 'double_points':
        this.activeTimers.set('double_points', {
          type: 'double_points',
          remaining: TIMED_POWERUP_DURATION,
          duration: TIMED_POWERUP_DURATION,
        });
        callbacks.onAnnounce({
          title: 'DOUBLE POINTS!',
          subtitle: '2X Points Active — 30s',
          accent: 'gold',
          duration: 3.0,
        });
        break;

      case 'nuke': {
        const nukePts = this.isActive('double_points') ? 800 : 400;
        callbacks.onNuke();
        callbacks.onAwardPoints(400, 'KABOOM');
        callbacks.onAnnounce({
          title: 'KABOOM!',
          subtitle: `Undead Obliterated — +${nukePts} PTS`,
          accent: 'gold',
          duration: 3.2,
        });
        break;
      }

      case 'carpenter': {
        const carpPts = this.isActive('double_points') ? 400 : 200;
        callbacks.onCarpenter();
        callbacks.onAwardPoints(200, 'CARPENTER');
        callbacks.onAnnounce({
          title: 'CARPENTER!',
          subtitle: `All Barriers Rebuilt — +${carpPts} PTS`,
          accent: 'green',
          duration: 3.0,
        });
        break;
      }

      case 'fire_sale':
        this.activeTimers.set('fire_sale', {
          type: 'fire_sale',
          remaining: TIMED_POWERUP_DURATION,
          duration: TIMED_POWERUP_DURATION,
        });
        callbacks.onFireSaleStart();
        callbacks.onAnnounce({
          title: 'FIRE SALE!',
          subtitle: 'All Mystery Boxes Active — 10 PTS',
          accent: 'cyan',
          duration: 3.2,
        });
        break;
    }
  }

  public isActive(type: PowerUpType): boolean {
    return this.activeTimers.has(type);
  }

  public getActiveList(): ActivePowerUp[] {
    return Array.from(this.activeTimers.values()).map((entry) => ({ ...entry }));
  }
}
