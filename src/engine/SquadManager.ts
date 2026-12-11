import * as THREE from 'three';
import type {
  AABB,
  BossHazardRing,
  CorridorTrapDef,
  FieldUpgradeId,
  MissionHUDState,
  OverrideRelayDef,
  PerkId,
  SquadMemberHUDState,
  SquadRoleId,
  WeaponId,
  WeaponInstance,
  ZoneId,
} from '../types';
import { MAP_DATA, getZoneAt } from '../config/mapData';
import {
  WEAPONS,
  createWeaponInstance,
  getAmmoCacheCost,
  getPapNextCost,
  getWeaponDamage,
  getWeaponDisplayName,
  getWeaponMagSize,
  getWeaponMaxReserve,
  getWeaponPapTier,
  getWeaponRpm,
} from '../config/weapons';
import { PERKS } from '../config/perks';
import { NeuralNet } from '../ai/NeuralNet';
import {
  AI_PITCH_DAMPING,
  PLAYER_CROUCH_EYE_OFFSET,
  PLAYER_DOWNED_EYE_OFFSET,
  PLAYER_EYE_OFFSET,
  PLAYER_SLIDE_EYE_OFFSET,
  decodeOutputsToControlInto,
  detectActiveTactics,
  extractSensors,
  getWeaponPower,
} from '../ai/Sensors';
import {
  AI_DECISION_DT,
  NN_INPUT_SIZE,
  type AIControlOutput,
  type DiscoveredTacticId,
  type SensorActivePrompt,
  type SensorPromptKind,
  type SensorWorldSnapshot,
} from '../ai/types';
import type { BossEvent, BossKind, SquadZombieTarget, ZombieManager } from './ZombieManager';
import type { BuiltMap } from './MapBuilder';
import type { VFXManager } from './VFXManager';
import type { PowerUpManager } from './PowerUpManager';

// ============================================================================
// Constants (exact 1:1 parity with PlayerController.ts & env_cuda_squad.py)
// ============================================================================

const PLAYER_RADIUS = 0.38;
const STANDING_HEIGHT = 1.85;
const CROUCH_HEIGHT = 1.2;
const SLIDE_HEIGHT = 1.05;
const CEILING_Y = 4.55;
const BASE_WALK_SPEED = 5.15;
const SPRINT_MULT = 1.52;
const CROUCH_MULT = 0.6;
const ADS_MULT = 0.62;
const JUMP_VELOCITY = 5.85;
const GRAVITY = -17.0;
const SLIDE_DURATION = 0.68;
const SLIDE_COOLDOWN = 0.85;
const SLIDE_STAMINA_COST = 18.0;
const SLIDE_INIT_SPEED = 10.6;
const SLIDE_INIT_SPEED_STAMIN = 11.8;
const SLIDE_CANCEL_SPRINT_MIN = 0.22;
const HIT_GRACE_DURATION = 0.28;
const MAX_ARMOR = 150;
const BLEEDOUT_DURATION = 30.0;
const REVIVE_CHANNEL_TIME = 3.0;
const REVIVE_REACH = 2.65;

export interface SquadRoleMeta {
  index: number;
  role: SquadRoleId;
  callsign: string;
  colorHex: string;
  colorNum: number;
  fieldUpgrade: FieldUpgradeId;
  fieldLabel: string;
  spawnOffset: [number, number];
}

export const SQUAD_ROLES: readonly SquadRoleMeta[] = [
  {
    index: 0,
    role: 'alpha',
    callsign: 'ALPHA',
    colorHex: '#38bdf8',
    colorNum: 0x38bdf8,
    fieldUpgrade: 'aether_shroud',
    fieldLabel: 'AETHER SHROUD',
    spawnOffset: [0, 0],
  },
  {
    index: 1,
    role: 'bravo',
    callsign: 'BRAVO',
    colorHex: '#34d399',
    colorNum: 0x34d399,
    fieldUpgrade: 'healing_aura',
    fieldLabel: 'HEALING AURA',
    spawnOffset: [-1.8, 0.8],
  },
  {
    index: 2,
    role: 'charlie',
    callsign: 'CHARLIE',
    colorHex: '#f59e0b',
    colorNum: 0xf59e0b,
    fieldUpgrade: 'frenzied_guard',
    fieldLabel: 'FRENZIED GUARD',
    spawnOffset: [1.8, 0.8],
  },
  {
    index: 3,
    role: 'delta',
    callsign: 'DELTA',
    colorHex: '#a855f7',
    colorNum: 0xa855f7,
    fieldUpgrade: 'energy_mine',
    fieldLabel: 'TESLA MINE',
    spawnOffset: [0, 1.9],
  },
];

const ZONE_TO_INDEX: Record<ZoneId, number> = {
  courtyard: 0,
  armory: 1,
  corridor: 2,
  generator: 3,
  reactor_yard: 4,
  containment_lab: 5,
};

export interface SquadOperator {
  meta: SquadRoleMeta;
  isHuman: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  yaw: number;
  pitch: number;
  hp: number;
  maxHp: number;
  armor: number;
  maxArmor: number;
  hitGraceTimer: number;
  damageCooldown: number;
  stamina: number;
  maxStamina: number;
  sprintExhausted: boolean;
  sprintRegenDelay: number;
  isGrounded: boolean;
  isSprinting: boolean;
  isCrouching: boolean;
  isSliding: boolean;
  slideTimer: number;
  slideCooldown: number;
  slideDirX: number;
  slideDirZ: number;
  phdBlastUsed: boolean;
  stuckLevel: number;

  // Downed / Revive state
  isDowned: boolean;
  isBledOut: boolean;
  bleedoutTimer: number;
  reviveProgress: number; // 0..1
  beingRevivedThisFrame: boolean;

  // Combat & Economy
  points: number;
  kills: number;
  headshots: number;
  revives: number;
  weapons: WeaponInstance[];
  activeWeaponIndex: number;
  reloadTimer: number;
  fireCooldown: number;
  knifeCooldown: number;
  interactCooldown: number;
  grenadeCooldown: number;
  switchCooldown: number;
  grenades: number;
  monkeyBombs: number;
  perks: Set<PerkId>;
  zone: ZoneId;

  // Field Upgrade
  fieldCharge: number; // 0..1
  fieldActiveTimer: number;
  energyMinePulsesLeft: number;
  energyMinePulseTimer: number;
  energyMinePos: THREE.Vector3;

  // Neural Brain (independent GRU-256 memory per operator!)
  brain: NeuralNet;
  sensorBuf: Float32Array;
  control: AIControlOutput;
  prevJump: boolean;
  prevCrouch: boolean;
  prevSprint: boolean;
  prevMonkey: boolean;
  prevField: boolean;
  activeTactics: DiscoveredTacticId[];
  thoughtSummary: string;

  // 3D Tactical Operator Rig
  mesh: THREE.Group;
  bodyPivot: THREE.Group;
  headMesh: THREE.Mesh;
  leftArm: THREE.Mesh;
  rightArm: THREE.Mesh;
  leftLeg: THREE.Mesh;
  rightLeg: THREE.Mesh;
  auraRing: THREE.Mesh;
  muzzleFlashMesh: THREE.Mesh;
  muzzleFlashTimer: number;
  animPhase: number;
}

export interface OverrideRelayRuntime {
  def: OverrideRelayDef;
  state: 'locked' | 'ready' | 'charging' | 'done';
  progress: number; // 0..1
  mesh: THREE.Group;
  coreMesh: THREE.Mesh;
  beaconMat: THREE.MeshBasicMaterial;
}

export interface CorridorTrapRuntime {
  def: CorridorTrapDef;
  activeTimer: number;
  cooldownTimer: number;
  mesh: THREE.Group;
  beamGroup: THREE.Group;
  switchLedMat: THREE.MeshStandardMaterial;
}

export interface HumanAlphaMutations {
  pointsDelta: number;
  healToFull: boolean;
  revived: boolean;
  armorRefilled: boolean;
  respawned: boolean;
}

export interface HumanSpecialInteractResult {
  prompt: SensorActivePrompt;
  consumedInteract: boolean;
  requiresHold?: boolean;
  holdProgress?: number;
}

interface HazardVisual {
  data: BossHazardRing;
  duration: number;
  elapsed: number;
  maxRadius: number;
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
}

export interface SquadStepContext {
  dt: number;
  round: number;
  difficulty?: 'classic' | 'hardcore';
  powerOn: boolean;
  instaKill: boolean;
  doublePoints: boolean;
  monkeyBombActive: boolean;
  unlockedZones: Set<ZoneId>;
  builtMap: BuiltMap;
  colliders: AABB[];
  zombies: ZombieManager;
  powerUps: PowerUpManager;
  vfx: VFXManager;
  onDoorOpened(doorId: string): void;
  onPowerActivated(): void;
  onMonkeyThrown(pos: THREE.Vector3, dir?: THREE.Vector3): void;
  onAnnounce(title: string, subtitle: string, accent: 'blood' | 'gold' | 'cyan' | 'green'): void;
  onMissionComplete(): void;
  onAIKill?(isHeadshot: boolean): void;
  onTrapKills?(count: number): void;
}

function emptyControl(): AIControlOutput {
  return {
    moveForward: 0,
    moveStrafe: 0,
    turnYawRate: 0,
    aimPitchRate: 0,
    sprint: false,
    fire: false,
    ads: false,
    reload: false,
    knife: false,
    interact: false,
    grenade: false,
    switchWeapon: false,
    jump: false,
    crouchSlide: false,
    monkeyBomb: false,
    fieldUpgrade: false,
  };
}

export class SquadManager {
  private readonly scene: THREE.Scene;
  public readonly operators: SquadOperator[] = [];
  public readonly relays: OverrideRelayRuntime[] = [];
  public readonly traps: CorridorTrapRuntime[] = [];
  private readonly hazards: HazardVisual[] = [];
  private nextHazardId = 1;

  public enabled = false;
  public humanAlpha = false;
  public missionStage: 0 | 1 | 2 | 3 = 0; // 0=Power, 1=Relays, 2=Warden Boss, 3=Complete
  public wardenSpawned = false;
  public missionCompleted = false;
  public activeCameraIndex = 0; // 0..3 = operator POV, 4 = overhead tactical squad cam

  private aiAccum = 0;
  private relayBossCount = 0;
  private difficulty: 'classic' | 'hardcore' = 'classic';

  // Bidirectional Human Alpha mutation queue (applied back to PlayerController each frame)
  private humanPointsDelta = 0;
  private humanHealToFull = false;
  private humanRevived = false;
  private humanArmorRefilled = false;
  private humanRespawned = false;

  // Reusable scratch collections & zombie velocity tracker (eliminates 20 Hz / 60 Hz GC churn)
  private readonly prevZombiePos = new Map<number, { x: number; z: number }>();
  private readonly squadNetsScratch: NeuralNet[] = [];
  private readonly squadInputsScratch: Float32Array[] = [];
  private readonly squadOutputsScratch: Float32Array[] = new Array(4);
  private readonly squadAttnScratch: Float32Array[] = [];
  private readonly livingPositionsScratch: THREE.Vector3[] = [];
  private readonly squadTargetsScratch: SquadZombieTarget[] = [];
  private readonly tmpOrigin = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpEnd = new THREE.Vector3();
  private readonly tmpGrenadePos = new THREE.Vector3();

  constructor(scene: THREE.Scene, templateBrain: NeuralNet) {
    this.scene = scene;
    for (let i = 0; i < SQUAD_ROLES.length; i++) {
      this.operators.push(this.createOperator(SQUAD_ROLES[i], templateBrain.shareWeights()));
      this.squadNetsScratch.push(this.operators[i].brain);
      this.squadInputsScratch.push(this.operators[i].sensorBuf);
      this.squadAttnScratch.push(this.operators[i].brain.lastActivations.squadAttn);
      this.squadTargetsScratch.push({
        index: i,
        pos: this.operators[i].pos,
        eyeY: PLAYER_EYE_OFFSET,
        isDowned: false,
        isCloaked: false,
        aggroPriority: 1.0,
      });
    }
    this.buildRelays();
    this.buildCorridorTraps();
    this.setVisible(false);
  }

  public setBrainTemplate(templateBrain: NeuralNet): void {
    for (let i = 0; i < this.operators.length; i++) {
      const shared = templateBrain.shareWeights();
      shared.resetMemory();
      this.operators[i].brain = shared;
      this.squadNetsScratch[i] = shared;
      this.squadAttnScratch[i] = shared.lastActivations.squadAttn;
    }
  }

  public dispose(): void {
    const disposeObject = (root: THREE.Object3D): void => {
      root.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry?.dispose();
          if (Array.isArray(obj.material)) {
            for (const m of obj.material) m.dispose();
          } else {
            obj.material?.dispose();
          }
        }
      });
      this.scene.remove(root);
    };
    for (const op of this.operators) disposeObject(op.mesh);
    for (const r of this.relays) disposeObject(r.mesh);
    for (const t of this.traps) disposeObject(t.mesh);
    for (const h of this.hazards) {
      this.scene.remove(h.mesh);
      h.mesh.geometry.dispose();
      h.mat.dispose();
    }
    this.hazards.length = 0;
    this.prevZombiePos.clear();
  }

  public setVisible(visible: boolean): void {
    for (const op of this.operators) {
      op.mesh.visible = visible;
    }
    for (const r of this.relays) {
      r.mesh.visible = visible;
    }
    for (const t of this.traps) {
      t.mesh.visible = visible;
    }
  }

  public reset(
    enabled: boolean,
    humanAlpha: boolean,
    templateBrain?: NeuralNet,
    difficulty: 'classic' | 'hardcore' = 'classic'
  ): void {
    this.enabled = enabled;
    this.humanAlpha = humanAlpha;
    this.difficulty = difficulty;
    this.missionStage = 0;
    this.wardenSpawned = false;
    this.missionCompleted = false;
    this.activeCameraIndex = 0;
    this.aiAccum = AI_DECISION_DT;
    this.relayBossCount = 0;
    this.humanPointsDelta = 0;
    this.humanHealToFull = false;
    this.humanRevived = false;
    this.humanArmorRefilled = false;
    this.humanRespawned = false;
    this.prevZombiePos.clear();

    for (const h of this.hazards) {
      this.scene.remove(h.mesh);
      h.mesh.geometry.dispose();
      h.mat.dispose();
    }
    this.hazards.length = 0;

    const baseHp = difficulty === 'hardcore' ? 80 : 100;
    const sp = MAP_DATA.playerSpawn;
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (templateBrain) {
        op.brain = templateBrain.shareWeights();
        this.squadNetsScratch[i] = op.brain;
        this.squadAttnScratch[i] = op.brain.lastActivations.squadAttn;
      }
      op.brain.resetMemory();
      op.isHuman = humanAlpha && i === 0;
      op.pos.set(sp.x + op.meta.spawnOffset[0], 0, sp.z + op.meta.spawnOffset[1]);
      op.vel.set(0, 0, 0);
      op.yaw = MAP_DATA.playerSpawnYaw;
      op.pitch = 0;
      op.hp = baseHp;
      op.maxHp = baseHp;
      op.armor = 0;
      op.maxArmor = MAX_ARMOR;
      op.hitGraceTimer = 0;
      op.damageCooldown = 10;
      op.stamina = 100;
      op.maxStamina = 100;
      op.sprintExhausted = false;
      op.sprintRegenDelay = 0;
      op.isGrounded = true;
      op.isSprinting = false;
      op.isCrouching = false;
      op.isSliding = false;
      op.slideTimer = 0;
      op.slideCooldown = 0;
      op.phdBlastUsed = false;
      op.stuckLevel = 0;
      op.isDowned = false;
      op.isBledOut = false;
      op.bleedoutTimer = BLEEDOUT_DURATION;
      op.reviveProgress = 0;
      op.beingRevivedThisFrame = false;
      op.points = 500;
      op.kills = 0;
      op.headshots = 0;
      op.revives = 0;
      op.weapons = [createWeaponInstance('m1911')];
      op.activeWeaponIndex = 0;
      op.reloadTimer = 0;
      op.fireCooldown = 0;
      op.knifeCooldown = 0;
      op.interactCooldown = 0;
      op.grenadeCooldown = 0;
      op.switchCooldown = 0;
      op.grenades = 2;
      op.monkeyBombs = 0;
      op.perks.clear();
      op.zone = getZoneAt(op.pos.x, op.pos.z);
      op.fieldCharge = 0.25; // start with 25% charge so squad unlocks Field Upgrades early
      op.fieldActiveTimer = 0;
      op.energyMinePulsesLeft = 0;
      op.energyMinePulseTimer = 0;
      op.control = emptyControl();
      op.prevJump = false;
      op.prevCrouch = false;
      op.prevSprint = false;
      op.prevMonkey = false;
      op.prevField = false;
      op.activeTactics = [];
      op.thoughtSummary = `${op.meta.callsign} standing by`;
      op.muzzleFlashTimer = 0;
      op.muzzleFlashMesh.visible = false;
      this.syncOperatorVisual(op, 0);
    }

    for (const r of this.relays) {
      r.state = 'locked';
      r.progress = 0;
      this.syncRelayVisual(r, 0);
    }
    for (const t of this.traps) {
      t.activeTimer = 0;
      t.cooldownTimer = 0;
      t.beamGroup.visible = false;
      t.switchLedMat.color.setHex(0x22c55e);
      t.switchLedMat.emissive.setHex(0x22c55e);
    }

    this.setVisible(enabled);
  }

  public syncHumanAlphaFromPlayer(
    pos: THREE.Vector3,
    vel: THREE.Vector3,
    yaw: number,
    pitch: number,
    hp: number,
    maxHp: number,
    armor: number,
    isDowned: boolean,
    points: number,
    weapons: WeaponInstance[],
    activeWeaponIndex: number,
    perks: Set<PerkId>,
    isCrouching: boolean,
    isSliding: boolean,
    extras?: {
      reloadTimer?: number;
      stamina?: number;
      maxStamina?: number;
      grenades?: number;
      monkeyBombs?: number;
      isGrounded?: boolean;
      hitGraceTimer?: number;
      bleedoutTimer?: number;
      isBledOut?: boolean;
    }
  ): void {
    const a = this.operators[0];
    if (!a || !a.isHuman) return;
    a.pos.copy(pos);
    a.vel.copy(vel);
    a.yaw = yaw;
    a.pitch = pitch;
    a.hp = hp;
    a.maxHp = maxHp;
    a.armor = armor;
    a.isDowned = isDowned;
    a.points = points;
    a.weapons = weapons;
    a.activeWeaponIndex = activeWeaponIndex;
    a.perks.clear();
    perks.forEach((p) => a.perks.add(p));
    a.isCrouching = isCrouching;
    a.isSliding = isSliding;
    if (extras) {
      if (extras.reloadTimer !== undefined) a.reloadTimer = extras.reloadTimer;
      if (extras.stamina !== undefined) a.stamina = extras.stamina;
      if (extras.maxStamina !== undefined) a.maxStamina = extras.maxStamina;
      if (extras.grenades !== undefined) a.grenades = extras.grenades;
      if (extras.monkeyBombs !== undefined) a.monkeyBombs = extras.monkeyBombs;
      if (extras.isGrounded !== undefined) a.isGrounded = extras.isGrounded;
      if (extras.hitGraceTimer !== undefined) a.hitGraceTimer = extras.hitGraceTimer;
      if (extras.bleedoutTimer !== undefined) a.bleedoutTimer = extras.bleedoutTimer;
      if (extras.isBledOut !== undefined) a.isBledOut = extras.isBledOut;
    }
    a.zone = getZoneAt(pos.x, pos.z);
  }

  public recordHumanAlphaKill(isHeadshot: boolean): void {
    const a = this.operators[0];
    if (!a || !a.isHuman) return;
    a.kills++;
    if (isHeadshot) a.headshots++;
    a.fieldCharge = Math.min(1.0, a.fieldCharge + 0.09);
  }

  public isHumanAlphaCloaked(): boolean {
    const a = this.operators[0];
    return Boolean(a && a.isHuman && a.meta.fieldUpgrade === 'aether_shroud' && a.fieldActiveTimer > 0);
  }

  public consumeHumanAlphaMutations(): HumanAlphaMutations {
    const out: HumanAlphaMutations = {
      pointsDelta: this.humanPointsDelta,
      healToFull: this.humanHealToFull,
      revived: this.humanRevived,
      armorRefilled: this.humanArmorRefilled,
      respawned: this.humanRespawned,
    };
    this.humanPointsDelta = 0;
    this.humanHealToFull = false;
    this.humanRevived = false;
    this.humanArmorRefilled = false;
    this.humanRespawned = false;
    return out;
  }

  private awardOperatorPoints(op: SquadOperator, delta: number): void {
    if (delta === 0) return;
    op.points += delta;
    if (op.isHuman) {
      this.humanPointsDelta += delta;
    }
  }

  public triggerHumanFieldUpgrade(ctx: SquadStepContext): boolean {
    const a = this.operators[0];
    if (!a || !a.isHuman || a.isDowned || a.fieldCharge < 1.0) return false;
    this.activateFieldUpgrade(a, ctx);
    return true;
  }

  public getSquadTargetsForZombies(): SquadZombieTarget[] {
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      const t = this.squadTargetsScratch[i];
      t.index = op.meta.index;
      t.pos = op.pos;
      t.eyeY = op.pos.y + this.getEyeOffset(op);
      t.isDowned = op.isDowned;
      t.isCloaked = op.meta.fieldUpgrade === 'aether_shroud' && op.fieldActiveTimer > 0;
      t.aggroPriority = op.meta.fieldUpgrade === 'frenzied_guard' && op.fieldActiveTimer > 0 ? 4.0 : 1.0;
    }
    return this.squadTargetsScratch;
  }

  public getLivingPositions(): readonly THREE.Vector3[] {
    this.livingPositionsScratch.length = 0;
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (!op.isDowned) {
        this.livingPositionsScratch.push(op.pos);
      }
    }
    return this.livingPositionsScratch;
  }

  public getSquadCentroid(out: THREE.Vector3): THREE.Vector3 {
    let sx = 0;
    let sz = 0;
    let cnt = 0;
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (!op.isDowned) {
        sx += op.pos.x;
        sz += op.pos.z;
        cnt++;
      }
    }
    if (cnt === 0) {
      for (let i = 0; i < this.operators.length; i++) {
        sx += this.operators[i].pos.x;
        sz += this.operators[i].pos.z;
      }
      cnt = this.operators.length || 1;
    }
    return out.set(sx / cnt, 0, sz / cnt);
  }

  public getSquadAttnMatrix(): Float32Array[] {
    return this.squadAttnScratch;
  }

  public applyPowerUpMaxAmmo(): void {
    for (const op of this.operators) {
      if (op.isHuman) continue;
      for (const w of op.weapons) {
        w.ammoInMag = getWeaponMagSize(w);
        w.reserveAmmo = getWeaponMaxReserve(w);
      }
      op.grenades = Math.max(op.grenades, 4);
      op.reloadTimer = 0;
    }
  }

  public applyPowerUpCarpenter(): void {
    for (const op of this.operators) {
      if (op.isHuman) continue;
      op.armor = op.maxArmor;
    }
  }

  public applyPowerUpPoints(amount: number): void {
    for (const op of this.operators) {
      if (op.isHuman) continue;
      op.points += amount;
    }
  }

  public getActiveSlowField(): { x: number; z: number; radius: number; factor: number } | null {
    const charlie = this.operators[2];
    if (charlie && !charlie.isDowned && charlie.fieldActiveTimer > 0) {
      return { x: charlie.pos.x, z: charlie.pos.z, radius: 8.5, factor: 0.52 };
    }
    return null;
  }

  public ingestBossEvents(events: BossEvent[]): void {
    for (const ev of events) {
      if (ev.type === 'warden_pillar_telegraph') {
        this.spawnHazardVisual('plasma_pillar', ev.pos.x, ev.pos.z, ev.radius, ev.duration);
      } else if (ev.type === 'warden_shockwave') {
        this.spawnHazardVisual('shockwave_ring', ev.pos.x, ev.pos.z, ev.maxRadius, 0.9);
      }
    }
  }

  public applySquadHit(
    targetIndex: number,
    damage: number,
    from: THREE.Vector3,
    knockback?: number
  ): { downedNow: boolean; armorBroken: boolean } {
    const op = this.operators[targetIndex];
    if (!op || op.isDowned || op.isHuman) return { downedNow: false, armorBroken: false };
    if (op.hitGraceTimer > 0) return { downedNow: false, armorBroken: false };

    op.hitGraceTimer = HIT_GRACE_DURATION;
    op.damageCooldown = 0;

    if (knockback && knockback > 0) {
      const kx = op.pos.x - from.x;
      const kz = op.pos.z - from.z;
      const kLen = Math.hypot(kx, kz);
      if (kLen > 1e-4) {
        op.vel.x += (kx / kLen) * knockback;
        op.vel.z += (kz / kLen) * knockback;
      }
    }

    // 60% Armor Vest absorption
    const prevArmor = op.armor;
    const absorbed = Math.min(op.armor, damage * 0.6);
    op.armor = Math.max(0, op.armor - absorbed);
    const hpDmg = damage - absorbed;
    op.hp = Math.max(0, op.hp - hpDmg);

    const armorBroken = prevArmor > 0 && op.armor <= 0;
    if (op.hp <= 0) {
      op.isDowned = true;
      op.isBledOut = false;
      op.bleedoutTimer = BLEEDOUT_DURATION;
      op.reviveProgress = 0;
      op.isSliding = false;
      op.isSprinting = false;
      op.vel.set(0, 0, 0);
      return { downedNow: true, armorBroken };
    }
    return { downedNow: false, armorBroken };
  }

  public isSquadWiped(): boolean {
    if (!this.enabled) return false;
    return this.operators.every((op) => op.isDowned);
  }

  /** True CoD Zombies Co-Op Rule: downed/bled-out teammates respawn cleanly at the start of the next round! */
  public respawnDownedOnNewRound(): void {
    if (!this.enabled) return;
    const sp = MAP_DATA.playerSpawn;
    const baseHp = this.difficulty === 'hardcore' ? 80 : 100;
    for (const op of this.operators) {
      // New round grenade refill (+2 up to 4) for living & respawned AI operators
      if (!op.isHuman) {
        op.grenades = Math.min(4, op.grenades + 2);
      }
      if (!op.isDowned) continue;
      op.isDowned = false;
      op.isBledOut = false;
      op.bleedoutTimer = BLEEDOUT_DURATION;
      op.reviveProgress = 0;
      op.beingRevivedThisFrame = false;
      op.maxHp = op.perks.has('juggernog') ? (this.difficulty === 'hardcore' ? 200 : 250) : baseHp;
      op.hp = op.maxHp;
      op.hitGraceTimer = 1.5;
      op.isCrouching = false;
      op.isSliding = false;
      op.reloadTimer = 0;
      op.energyMinePulsesLeft = 0;
      op.pos.set(sp.x + op.meta.spawnOffset[0], 0, sp.z + op.meta.spawnOffset[1]);
      op.vel.set(0, 0, 0);
      op.zone = getZoneAt(op.pos.x, op.pos.z);
      if (op.isHuman) {
        this.humanRespawned = true;
      } else {
        // Ensure respawned AI bot has usable ammo
        const curW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
        if (curW && curW.ammoInMag === 0 && curW.reserveAmmo === 0) {
          curW.ammoInMag = getWeaponMagSize(curW);
          curW.reserveAmmo = Math.max(getWeaponMagSize(curW) * 2, Math.round(getWeaponMaxReserve(curW) * 0.5));
        }
      }
    }
  }

  public getActiveHazards(): BossHazardRing[] {
    return this.hazards.map((h) => h.data);
  }

  public getMissionHUDState(): MissionHUDState {
    const done = this.relays.filter((r) => r.state === 'done').length;
    const charging = this.relays.find((r) => r.state === 'charging');
    if (this.missionCompleted) {
      return {
        stage: 3,
        title: 'OPERATION LAZARUS COMPLETE',
        detail: 'Bunker 04 Liberated — Endless Overdrive Active',
        relaysDone: 3,
        relaysTotal: 3,
        activeRelayProgress: 1,
        completed: true,
      };
    }
    if (this.missionStage === 0) {
      return {
        stage: 0,
        title: 'STEP 1 // RESTORE GRID POWER',
        detail: 'Breach Generator Hall and activate the main Power Switch',
        relaysDone: 0,
        relaysTotal: 3,
        activeRelayProgress: 0,
        completed: false,
      };
    }
    if (this.missionStage === 1) {
      return {
        stage: 1,
        title: `STEP 2 // OVERLOAD RELAYS (${done}/3)`,
        detail: charging
          ? `Defend ${charging.def.name} (${Math.round(charging.progress * 100)}%)`
          : 'Activate Containment Relays in Armory, Mess Hall & Lab',
        relaysDone: done,
        relaysTotal: 3,
        activeRelayProgress: charging ? charging.progress : 0,
        completed: false,
      };
    }
    return {
      stage: 2,
      title: 'STEP 3 // SLAY THE LAZARUS WARDEN',
      detail: 'Eliminate the 3-Phase Raid Boss in North Reactor Yard',
      relaysDone: 3,
      relaysTotal: 3,
      activeRelayProgress: 1,
      completed: false,
    };
  }

  public getSquadHUDState(): SquadMemberHUDState[] {
    return this.operators.map((op) => {
      const activeW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
      return {
        index: op.meta.index,
        role: op.meta.role,
        callsign: op.meta.callsign,
        fieldUpgrade: op.meta.fieldUpgrade,
        fieldUpgradeLabel: op.meta.fieldLabel,
        fieldCharge: op.fieldCharge,
        fieldActive: op.fieldActiveTimer > 0,
        isHuman: op.isHuman,
        hp: Math.round(op.hp),
        maxHp: op.maxHp,
        armor: Math.round(op.armor),
        maxArmor: op.maxArmor,
        isDowned: op.isDowned,
        bleedoutFrac: op.isDowned ? Math.max(0, op.bleedoutTimer / BLEEDOUT_DURATION) : 1,
        reviveProgress: op.reviveProgress,
        zone: op.zone,
        points: Math.round(op.points),
        kills: op.kills,
        revives: op.revives,
        weaponName: activeW ? getWeaponDisplayName(activeW) : 'M1911',
        papTier: activeW ? getWeaponPapTier(activeW) : 0,
        activeCam: this.activeCameraIndex === op.meta.index,
      };
    });
  }

  public getPrimaryCameraOperator(): SquadOperator {
    const idx = Math.max(0, Math.min(3, this.activeCameraIndex));
    return this.operators[idx];
  }

  /**
   * Main per-frame update for the 4-AI Squad, 3-Step Mission Relays, Corridor Traps & Boss Hazards.
   */
  public update(ctx: SquadStepContext): void {
    if (!this.enabled) return;
    const { dt } = ctx;

    // 1. Update Mission stage & 3 Containment Relays
    this.updateMissionAndRelays(ctx);

    // 2. Update 2 Corridor Arc/Plasma Traps
    this.updateCorridorTraps(ctx);

    // 3. Update 3D Boss Hazard Rings (Plasma Pillars & Jumpable Shockwave Ring)
    this.updateHazards(dt);

    // 4. Locked 20 Hz Neural Decision Cadence across all AI Squad Operators
    this.aiAccum += dt;
    if (this.aiAccum >= AI_DECISION_DT) {
      this.aiAccum %= AI_DECISION_DT;
      this.stepNeuralDecisions(ctx);
    }

    // 5. Continuous physics, combat, revives, Field Upgrades & visual animations
    for (let i = 0; i < this.operators.length; i++) {
      this.operators[i].beingRevivedThisFrame = false;
    }

    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      // Field upgrade passive charge & active timer
      if (op.fieldActiveTimer > 0) {
        op.fieldActiveTimer = Math.max(0, op.fieldActiveTimer - dt);
      } else if (!op.isDowned) {
        op.fieldCharge = Math.min(1.0, op.fieldCharge + dt * 0.022);
      }

      // Delta's Tesla Energy Mine multi-pulse detonation
      if (op.energyMinePulsesLeft > 0) {
        op.energyMinePulseTimer -= dt;
        if (op.energyMinePulseTimer <= 0) {
          op.energyMinePulsesLeft--;
          op.energyMinePulseTimer = 0.85;
          const res = ctx.zombies.damageZombiesInRadius(
            op.energyMinePos,
            6.2,
            1350,
            ctx.instaKill,
            ctx.doublePoints,
            true,
            8.5
          );
          for (const r of res) {
            if (r.killed) {
              op.kills++;
              this.awardOperatorPoints(op, r.pointsAwarded);
              ctx.onAIKill?.(false);
              ctx.powerUps.maybeDrop(r.zombie.position);
            }
          }
          ctx.vfx.spawnExplosion(op.energyMinePos, 5.0, 0x38bdf8);
        }
      }

      if (op.isHuman) {
        this.syncOperatorVisual(op, dt);
        continue;
      }

      this.stepAIOperator(op, ctx);
    }

    // 5b. Decay unchanneled revive progress & apply lightweight pairwise operator separation (prevents stacking/camera clipping)
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (op.isDowned && !op.beingRevivedThisFrame && op.reviveProgress > 0) {
        op.reviveProgress = Math.max(0, op.reviveProgress - dt * 0.45);
      }
    }
    const minSep = 0.85;
    for (let i = 0; i < this.operators.length; i++) {
      const a = this.operators[i];
      if (a.isDowned) continue;
      for (let j = i + 1; j < this.operators.length; j++) {
        const b = this.operators[j];
        if (b.isDowned) continue;
        const dx = b.pos.x - a.pos.x;
        const dz = b.pos.z - a.pos.z;
        const d = Math.hypot(dx, dz);
        if (d < minSep) {
          const nx = d > 1e-4 ? dx / d : Math.cos(i + j);
          const nz = d > 1e-4 ? dz / d : Math.sin(i + j);
          const push = (minSep - d) * 0.5;
          if (!a.isHuman) {
            this.moveAndCollide3D(a, -nx * push, 0, -nz * push, STANDING_HEIGHT, ctx.colliders);
          }
          if (!b.isHuman) {
            this.moveAndCollide3D(b, nx * push, 0, nz * push, STANDING_HEIGHT, ctx.colliders);
          }
        }
      }
    }

    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (!op.isHuman) {
        this.syncOperatorVisual(op, dt);
      }
    }

    // 6. Hide active POV operator's own 3D mesh (and any teammate overlapping POV camera < 0.55m)
    const camOp = this.activeCameraIndex < 4 ? this.operators[this.activeCameraIndex] : null;
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (!this.enabled) {
        op.mesh.visible = false;
      } else if (this.activeCameraIndex === 4) {
        op.mesh.visible = !op.isBledOut;
      } else if (this.activeCameraIndex === i || op.isBledOut) {
        op.mesh.visible = false;
      } else if (camOp) {
        const distToCam = Math.hypot(op.pos.x - camOp.pos.x, op.pos.z - camOp.pos.z);
        op.mesh.visible = distToCam >= 0.55;
      } else {
        op.mesh.visible = true;
      }
    }
  }

  /**
   * Lets a human player (in Play-With-3-AI mode) interact with Relays, Corridor Traps, or Revive downed AI teammates!
   */
  public tryHumanSpecialInteract(
    ctx: SquadStepContext,
    pressed: boolean,
    held: boolean
  ): HumanSpecialInteractResult | null {
    const a = this.operators[0];
    if (!a || !a.isHuman || a.isDowned) return null;

    // 1. Revive downed (non-bled-out) teammate in reach (highest priority!)
    for (let i = 1; i < this.operators.length; i++) {
      const mate = this.operators[i];
      if (!mate.isDowned || mate.isBledOut) continue;
      const d = Math.hypot(mate.pos.x - a.pos.x, mate.pos.z - a.pos.z);
      if (d <= REVIVE_REACH) {
        let consumed = false;
        if (held || pressed) {
          mate.beingRevivedThisFrame = true;
          mate.reviveProgress = Math.min(1, mate.reviveProgress + ctx.dt / REVIVE_CHANNEL_TIME);
          consumed = true;
          if (mate.reviveProgress >= 1) {
            this.completeRevive(a, mate, ctx);
          }
        }
        return {
          prompt: {
            kind: 'revive',
            canAfford: true,
            cost: 0,
            weaponDelta: 0,
            label: `REVIVE ${mate.meta.callsign}`,
          },
          consumedInteract: consumed,
          requiresHold: true,
          holdProgress: mate.reviveProgress,
        };
      }
    }

    // 2. Containment Relays (when Power ON)
    if (ctx.powerOn) {
      for (const r of this.relays) {
        if (r.state !== 'ready') continue;
        const d = Math.hypot(r.def.x - a.pos.x, r.def.z - a.pos.z);
        if (d <= 2.9 && r.def.zone === a.zone) {
          if (pressed) {
            this.startRelayCharge(r, ctx);
          }
          return {
            prompt: {
              kind: 'relay',
              canAfford: true,
              cost: 0,
              weaponDelta: 0,
              label: `OVERLOAD ${r.def.name.toUpperCase()}`,
            },
            consumedInteract: pressed,
          };
        }
      }
    }

    // 3. Corridor Arc/Plasma Traps (zone-checked & Power-gated with cooldown status prompt!)
    for (const tr of this.traps) {
      if (tr.def.zone !== a.zone) continue;
      const d = Math.hypot(tr.def.switchX - a.pos.x, tr.def.switchZ - a.pos.z);
      if (d <= 2.8) {
        if (!ctx.powerOn) {
          return {
            prompt: {
              kind: 'corridor_trap',
              canAfford: false,
              cost: tr.def.cost,
              weaponDelta: 0,
              label: `${tr.def.name.toUpperCase()} (REQUIRES POWER)`,
            },
            consumedInteract: false,
          };
        }
        if (tr.activeTimer > 0) {
          return {
            prompt: {
              kind: 'corridor_trap',
              canAfford: false,
              cost: 0,
              weaponDelta: 0,
              label: `${tr.def.name.toUpperCase()} ACTIVE (${Math.ceil(tr.activeTimer)}s)`,
            },
            consumedInteract: false,
          };
        }
        if (tr.cooldownTimer > 0) {
          return {
            prompt: {
              kind: 'corridor_trap',
              canAfford: false,
              cost: 0,
              weaponDelta: 0,
              label: `${tr.def.name.toUpperCase()} COOLING (${Math.ceil(tr.cooldownTimer)}s)`,
            },
            consumedInteract: false,
          };
        }
        const canAfford = a.points >= tr.def.cost;
        let consumed = false;
        if (pressed && canAfford) {
          this.awardOperatorPoints(a, -tr.def.cost);
          this.activateCorridorTrap(tr, ctx);
          consumed = true;
        }
        return {
          prompt: {
            kind: 'corridor_trap',
            canAfford,
            cost: tr.def.cost,
            weaponDelta: 0,
            label: `${tr.def.name.toUpperCase()}`,
          },
          consumedInteract: consumed,
        };
      }
    }

    return null;
  }

  // ==========================================================================
  // Neural Decision Pass (20 Hz Decentralized GRU-256 + Learned Comms)
  // ==========================================================================

  private stepNeuralDecisions(ctx: SquadStepContext): void {
    const zList: SensorWorldSnapshot['zombies'] = [];
    const seenIds = new Set<number>();
    const invDecDt = 1.0 / AI_DECISION_DT;
    for (let zi = 0; zi < ctx.zombies.zombies.length; zi++) {
      const z = ctx.zombies.zombies[zi];
      if (z.countedDead || z.state === 'dying') continue;
      seenIds.add(z.id);
      const prev = this.prevZombiePos.get(z.id);
      let vx = 0;
      let vz = 0;
      if (prev) {
        vx = Math.max(-12, Math.min(12, (z.position.x - prev.x) * invDecDt));
        vz = Math.max(-12, Math.min(12, (z.position.z - prev.z) * invDecDt));
        prev.x = z.position.x;
        prev.z = z.position.z;
      } else {
        this.prevZombiePos.set(z.id, { x: z.position.x, z: z.position.z });
      }
      const headOffset =
        z.kind === 'lazarus_warden'
          ? 2.75
          : z.kind === 'tesla_abomination'
            ? 2.34
            : z.kind === 'panzer_soldat'
              ? 2.22
              : z.kind === 'brute'
                ? 2.08
                : z.kind === 'hellhound'
                  ? 0.72
                  : z.kind === 'crawler'
                    ? 0.44
                    : 1.64;
      zList.push({
        x: z.position.x,
        y: z.position.y,
        z: z.position.z,
        vx,
        vz,
        speed: z.speed,
        headY: z.position.y + headOffset,
        bodyRadius: z.bodyRadius,
        alive: true,
        isCrawler: z.kind === 'crawler',
        isHellhound: z.kind === 'hellhound',
        isBoss: Boolean(z.isBoss),
      });
    }
    if (this.prevZombiePos.size > seenIds.size + 16) {
      for (const id of this.prevZombiePos.keys()) {
        if (!seenIds.has(id)) this.prevZombiePos.delete(id);
      }
    }

    const powerUps = ctx.powerUps.drops.map((p) => ({
      x: p.position.x,
      z: p.position.z,
      type: p.type,
    }));

    let doorMask = 0;
    for (let d = 0; d < ctx.builtMap.doors.length; d++) {
      if (ctx.builtMap.doors[d].isOpen) doorMask |= 1 << d;
    }

    const activeBoss = ctx.zombies.getActiveBossState();
    const bossPhaseNorm = activeBoss ? activeBoss.phase / 3.0 : 0.0;
    const bossHpRatio =
      activeBoss && activeBoss.maxHp > 0 ? Math.max(0, Math.min(1, activeBoss.hp / activeBoss.maxHp)) : 0.0;
    const missionTarget = this.getMissionTargetPosition(ctx);
    const missionStageNorm = this.missionStage / 3.0;
    const relaySensors = this.relays.map((r) => ({
      state: r.state === 'done' ? 3 : r.state === 'charging' ? 2 : r.state === 'ready' ? 1 : 0,
      progress: r.progress,
      x: r.def.x,
      z: r.def.z,
    }));

    // Precompute 5m threat pressure per operator so every squadmate sees who is getting swarmed!
    const opThreatPressure = this.operators.map((o) => {
      let closeZ = 0;
      for (let zi = 0; zi < zList.length; zi++) {
        const z = zList[zi];
        const dx = z.x - o.pos.x;
        const dz = z.z - o.pos.z;
        if (dx * dx + dz * dz <= 25.0) closeZ++;
      }
      return Math.min(1.0, closeZ / 6.0);
    });

    // Build 168-dim sensors for ALL 4 operators (including Human Alpha shadow state in coop_3ai
    // so Bravo/Charlie/Delta attend to Human Alpha's GRU-256 latent via 4x4 TarMAC Attention!)
    const snapshots: SensorWorldSnapshot[] = new Array(this.operators.length);

    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];

      const teammates: NonNullable<SensorWorldSnapshot['teammates']> = [];
      for (let j = 0; j < this.operators.length; j++) {
        if (j === i) continue;
        const m = this.operators[j];
        teammates.push({
          x: m.pos.x,
          z: m.pos.z,
          hpRatio: m.maxHp > 0 ? m.hp / m.maxHp : 0,
          isDowned: m.isDowned,
          points: m.points,
          fieldCharge: m.fieldCharge,
          fieldActive: m.fieldActiveTimer > 0,
          isReloading: m.reloadTimer > 0,
          threatPressure: opThreatPressure[j],
          bleedoutRatio: m.isDowned ? Math.max(0, Math.min(1, m.bleedoutTimer / BLEEDOUT_DURATION)) : 0,
        });
      }

      const activeW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
      const altW = op.weapons.length > 1 ? op.weapons[(op.activeWeaponIndex + 1) % op.weapons.length] : null;
      const prompt = this.computeOperatorPrompt(op, ctx);

      // Border doors & nearest stations (unbiased geometry, zero priority router!)
      const reachable = new Set<ZoneId>(ctx.unlockedZones);
      reachable.add(op.zone);
      const borderDoors: SensorWorldSnapshot['borderDoors'] = [];
      for (let d = 0; d < ctx.builtMap.doors.length; d++) {
        const door = ctx.builtMap.doors[d];
        if (!door.isOpen && (reachable.has(door.def.connects[0]) || reachable.has(door.def.connects[1]))) {
          borderDoors.push({ x: door.def.x, z: door.def.z, cost: door.def.cost, doorIndex: d });
        }
      }

      const availableStations: SensorWorldSnapshot['availableStations'] = [];
      if (!ctx.powerOn && reachable.has(MAP_DATA.powerSwitch.zone)) {
        availableStations.push({ x: MAP_DATA.powerSwitch.x, z: MAP_DATA.powerSwitch.z, cost: 0, kind: 'power' });
      }
      for (const r of this.relays) {
        if (r.state === 'ready' && reachable.has(r.def.zone)) {
          availableStations.push({ x: r.def.x, z: r.def.z, cost: 0, kind: 'relay' });
        }
      }
      for (const pm of MAP_DATA.perkMachines) {
        if (op.perks.has(pm.id) || !reachable.has(pm.zone)) continue;
        const spec = PERKS[pm.id];
        if (spec.requiresPower && !ctx.powerOn) continue;
        availableStations.push({ x: pm.x, z: pm.z, cost: spec.cost, kind: 'perk' });
      }
      if (ctx.powerOn && reachable.has(MAP_DATA.packAPunch.zone) && getWeaponPapTier(activeW) < 3) {
        availableStations.push({
          x: MAP_DATA.packAPunch.x,
          z: MAP_DATA.packAPunch.z,
          cost: getPapNextCost(activeW) ?? 5000,
          kind: 'pap',
        });
      }
      for (const bench of MAP_DATA.armorBenches) {
        if (reachable.has(bench.zone) && (op.armor < op.maxArmor || op.monkeyBombs < 2)) {
          availableStations.push({ x: bench.x, z: bench.z, cost: 1000, kind: 'armor_bench' });
        }
      }
      if (activeW && activeW.reserveAmmo < getWeaponMaxReserve(activeW) * 0.85) {
        const acCost = getAmmoCacheCost(activeW);
        for (const ac of MAP_DATA.ammoCaches) {
          if (reachable.has(ac.zone)) {
            availableStations.push({ x: ac.x, z: ac.z, cost: acCost, kind: 'ammo_refill' });
          }
        }
      }

      // Boss ground hazard detection
      let inHazard = 0;
      let shockIncoming = 0;
      for (const h of this.hazards) {
        const hd = Math.hypot(op.pos.x - h.data.x, op.pos.z - h.data.z);
        if (h.data.kind === 'plasma_pillar' && hd <= h.data.radius + 0.5) {
          inHazard = Math.max(inHazard, 0.4 + 0.6 * h.data.progress);
        } else if (h.data.kind === 'shockwave_ring') {
          const gap = hd - h.data.currentRadius;
          if (gap > -1.0 && gap < 4.5) {
            shockIncoming = Math.max(shockIncoming, 1.0 - Math.abs(gap) / 4.5);
          }
        }
      }

      let trapReady = 0;
      for (const tr of this.traps) {
        if (tr.activeTimer <= 0 && tr.cooldownTimer <= 0 && op.points >= tr.def.cost) {
          const td = Math.hypot(op.pos.x - tr.def.switchX, op.pos.z - tr.def.switchZ);
          if (td < 8.0) trapReady = 1.0;
        }
      }

      const snap: SensorWorldSnapshot = {
        playerX: op.pos.x,
        playerY: op.pos.y,
        playerZ: op.pos.z,
        playerVx: op.vel.x,
        playerVz: op.vel.z,
        playerYaw: op.yaw,
        playerPitch: op.pitch,
        stuckLevel: op.stuckLevel,
        doorMask,
        hp: op.hp,
        maxHp: op.maxHp,
        armor: op.armor,
        maxArmor: op.maxArmor,
        hitGraceActive: op.hitGraceTimer > 0,
        stamina: op.stamina,
        maxStamina: op.maxStamina,
        points: op.points,
        magAmmo: activeW.ammoInMag,
        magSize: getWeaponMagSize(activeW),
        reserveAmmo: activeW.reserveAmmo,
        maxReserve: getWeaponMaxReserve(activeW),
        isReloading: op.reloadTimer > 0,
        grenades: op.grenades,
        maxGrenades: 4,
        monkeyBombs: op.monkeyBombs,
        maxMonkeyBombs: 2,
        isSliding: op.isSliding,
        isCrouching: op.isCrouching,
        isGrounded: op.isGrounded,
        slideReady: !op.isSliding && op.slideCooldown <= 0 && op.stamina >= SLIDE_STAMINA_COST,
        hasJuggernog: op.perks.has('juggernog'),
        hasPhdSlider: op.perks.has('phd_slider'),
        powerOn: ctx.powerOn,
        round: ctx.round,
        bossActive: activeBoss !== null,
        monkeyActive: ctx.monkeyBombActive,
        claimReady: false,
        activeWeaponId: activeW.id,
        activeWeaponUpgraded: activeW.upgraded,
        activeWeaponPapTier: getWeaponPapTier(activeW),
        altWeaponHasAmmo: Boolean(altW && altW.ammoInMag + altW.reserveAmmo > 0),
        altWeaponId: altW?.id,
        altWeaponPapTier: altW ? getWeaponPapTier(altW) : 0,
        unlockedZones: ctx.unlockedZones,
        ownedPerks: op.perks,
        weapons: op.weapons.map((w) => ({ id: w.id, upgraded: w.upgraded, papTier: getWeaponPapTier(w) })),
        zombies: zList,
        borderDoors,
        availableStations,
        activePrompt: prompt,
        powerUps,
        squadRole: op.meta.role,
        fieldUpgradeCharge: op.fieldCharge,
        fieldUpgradeActive: op.fieldActiveTimer > 0,
        isDowned: op.isDowned,
        ownZoneIndex: ZONE_TO_INDEX[op.zone] ?? 0,
        teammates,
        missionStage: missionStageNorm,
        missionTarget,
        relays: relaySensors,
        bossPhaseNorm,
        bossHpRatio,
        inHazardZone: inHazard,
        shockwaveIncoming: shockIncoming,
        corridorTrapReady: trapReady,
      };

      snapshots[i] = snap;
      extractSensors(snap, ctx.colliders, op.sensorBuf);
    }

    // Synchronous Differentiable 4x4 Multi-Head Squad Attention (TarMAC) over all 4 GRU-256 latents!
    const squadOutputs = NeuralNet.forwardSquad(
      this.squadNetsScratch,
      this.squadInputsScratch,
      this.squadOutputsScratch
    );

    const povIdx = this.activeCameraIndex < 4 ? this.activeCameraIndex : 0;
    for (let i = 0; i < this.operators.length; i++) {
      const op = this.operators[i];
      if (op.isHuman) continue;
      decodeOutputsToControlInto(squadOutputs[i], op.control);
      if (i === povIdx || (this.humanAlpha && i === 1)) {
        const interp = detectActiveTactics(snapshots[i], op.sensorBuf, op.control);
        op.activeTactics = interp.tactics;
        op.thoughtSummary = `${op.meta.callsign}: ${interp.thought}`;
      }
    }
  }

  // ==========================================================================
  // Individual AI Operator Physics, Combat, Revives & Field Upgrades
  // ==========================================================================

  private stepAIOperator(op: SquadOperator, ctx: SquadStepContext): void {
    const { dt, colliders } = ctx;
    const c = op.control;

    // Timers
    op.fireCooldown = Math.max(0, op.fireCooldown - dt);
    op.knifeCooldown = Math.max(0, op.knifeCooldown - dt);
    op.interactCooldown = Math.max(0, op.interactCooldown - dt);
    op.grenadeCooldown = Math.max(0, op.grenadeCooldown - dt);
    op.switchCooldown = Math.max(0, op.switchCooldown - dt);
    op.hitGraceTimer = Math.max(0, op.hitGraceTimer - dt);
    op.slideCooldown = Math.max(0, op.slideCooldown - dt);
    op.damageCooldown += dt;
    if (op.muzzleFlashTimer > 0) {
      op.muzzleFlashTimer = Math.max(0, op.muzzleFlashTimer - dt);
      op.muzzleFlashMesh.visible = op.muzzleFlashTimer > 0;
    }

    // Downed / Bled-out state (real 30s bleedout clears perks until next-round respawn!)
    if (op.isDowned) {
      if (!op.isBledOut) {
        op.bleedoutTimer = Math.max(0, op.bleedoutTimer - dt);
        if (op.bleedoutTimer <= 0) {
          op.isBledOut = true;
          op.reviveProgress = 0;
          op.perks.clear();
          op.maxHp = this.difficulty === 'hardcore' ? 80 : 100;
          op.maxStamina = 100;
          ctx.onAnnounce(`${op.meta.callsign} BLED OUT`, 'Respawns Next Round (Perks Lost)', 'blood');
          return;
        }
        op.yaw = Math.atan2(Math.sin(op.yaw + c.turnYawRate * dt), Math.cos(op.yaw + c.turnYawRate * dt));
        op.pitch = Math.max(-0.85, Math.min(0.65, op.pitch + (c.aimPitchRate - op.pitch * AI_PITCH_DAMPING) * dt));
        const sinY = Math.sin(op.yaw);
        const cosY = Math.cos(op.yaw);
        const crawlX = (-sinY * c.moveForward + cosY * c.moveStrafe) * 1.15;
        const crawlZ = (-cosY * c.moveForward - sinY * c.moveStrafe) * 1.15;
        this.moveAndCollide3D(op, crawlX * dt, 0, crawlZ * dt, 0.9, colliders);
        op.zone = getZoneAt(op.pos.x, op.pos.z);
      }
      return;
    }

    // Health regeneration (exact parity with env_cuda_squad.py)
    const regenDelay = op.perks.has('quick_revive') ? 1.8 : 3.0;
    if (op.damageCooldown >= regenDelay && op.hp < op.maxHp) {
      op.hp = Math.min(op.maxHp, op.hp + op.maxHp * 0.48 * dt);
    }

    // Camera Look
    op.yaw = Math.atan2(Math.sin(op.yaw + c.turnYawRate * dt), Math.cos(op.yaw + c.turnYawRate * dt));
    op.pitch = Math.max(-0.85, Math.min(0.65, op.pitch + (c.aimPitchRate - op.pitch * AI_PITCH_DAMPING) * dt));

    const sinY = Math.sin(op.yaw);
    const cosY = Math.cos(op.yaw);
    const fwdX = -sinY;
    const fwdZ = -cosY;
    const rightX = cosY;
    const rightZ = -sinY;

    const jumpPress = c.jump && !op.prevJump;
    const crouchPress = c.crouchSlide && !op.prevCrouch;
    const sprintPress = c.sprint && !op.prevSprint;
    const monkeyPress = c.monkeyBomb && !op.prevMonkey;
    op.prevJump = c.jump;
    op.prevCrouch = c.crouchSlide;
    op.prevSprint = c.sprint;
    op.prevMonkey = c.monkeyBomb;
    op.prevField = c.fieldUpgrade;

    const hasStamin = op.perks.has('stamin_up');
    const hasPhd = op.perks.has('phd_slider');
    const cloakBoost = op.meta.fieldUpgrade === 'aether_shroud' && op.fieldActiveTimer > 0 ? 1.3 : 1.0;

    // Tactical Sprint-Slide + Slide-Cancel #1/#2 + PhD Shockwave
    if (
      crouchPress &&
      !op.isSliding &&
      op.isSprinting &&
      op.isGrounded &&
      op.slideCooldown <= 0 &&
      op.stamina >= SLIDE_STAMINA_COST
    ) {
      const vLen = Math.hypot(op.vel.x, op.vel.z);
      op.slideDirX = vLen > 0.25 ? op.vel.x / vLen : fwdX;
      op.slideDirZ = vLen > 0.25 ? op.vel.z / vLen : fwdZ;
      op.isSliding = true;
      op.isCrouching = true;
      op.isSprinting = false;
      op.slideTimer = SLIDE_DURATION;
      op.phdBlastUsed = false;
      op.stamina = Math.max(0, op.stamina - SLIDE_STAMINA_COST);
      op.sprintRegenDelay = 0.55;
      const initSpd = (hasStamin ? SLIDE_INIT_SPEED_STAMIN : SLIDE_INIT_SPEED) * cloakBoost;
      op.vel.x = op.slideDirX * initSpd;
      op.vel.z = op.slideDirZ * initSpd;
    }

    const headroom = this.hasHeadroomToStand(op, colliders);
    if (op.isSliding) {
      const elapsed = SLIDE_DURATION - op.slideTimer;
      if (jumpPress && op.isGrounded && headroom) {
        op.isSliding = false;
        op.slideTimer = 0;
        op.slideCooldown = SLIDE_COOLDOWN;
        op.vel.y = JUMP_VELOCITY;
        op.isGrounded = false;
      } else if (sprintPress && elapsed >= SLIDE_CANCEL_SPRINT_MIN && !op.sprintExhausted && op.stamina > 0.01 && headroom) {
        op.isSliding = false;
        op.slideTimer = 0;
        op.slideCooldown = SLIDE_COOLDOWN;
        op.isCrouching = false;
        op.isSprinting = true;
      } else {
        op.slideTimer = Math.max(0, op.slideTimer - dt);
        if (op.slideTimer <= 0) {
          op.isSliding = false;
          op.slideCooldown = SLIDE_COOLDOWN;
        }
      }

      // PhD Slider 4m blast on slide contact
      if (op.isSliding && hasPhd && !op.phdBlastUsed) {
        const alive = ctx.zombies.zombies.filter((z) => !z.countedDead && z.state !== 'dying');
        let hitNear = false;
        for (let zi = 0; zi < alive.length; zi++) {
          const z = alive[zi];
          if (Math.hypot(z.position.x - op.pos.x, z.position.z - op.pos.z) <= 1.65) {
            hitNear = true;
            break;
          }
        }
        if (hitNear) {
          op.phdBlastUsed = true;
          const res = ctx.zombies.damageZombiesInRadius(
            op.pos,
            4.0,
            450 + ctx.round * 95,
            ctx.instaKill,
            ctx.doublePoints,
            false,
            14.5
          );
          for (const r of res) {
            if (r.killed) {
              op.kills++;
              op.points += r.pointsAwarded;
              ctx.onAIKill?.(false);
              ctx.powerUps.maybeDrop(r.zombie.position);
            }
          }
          ctx.vfx.spawnExplosion(op.pos, 3.6, 0xa855f7);
        }
      }
    }

    const activeW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
    const wSpec = WEAPONS[activeW.id];
    const baseSpd = BASE_WALK_SPEED * wSpec.moveSpeedMult * (hasStamin ? 1.18 : 1.0) * cloakBoost;

    if (!op.isSliding) {
      op.isCrouching = c.crouchSlide ? true : headroom ? false : op.isCrouching;
      const canSprint =
        !c.ads &&
        c.sprint &&
        c.moveForward > 0.2 &&
        !op.sprintExhausted &&
        op.stamina > 0.01 &&
        (!op.isCrouching || headroom);
      if (canSprint && headroom) op.isCrouching = false;
      op.isSprinting = canSprint && !op.isCrouching;

      if (op.isSprinting) {
        op.sprintRegenDelay = 0.55;
        op.stamina = Math.max(0, op.stamina - 24 * dt);
      } else {
        op.sprintRegenDelay = Math.max(0, op.sprintRegenDelay - dt);
        if (op.sprintRegenDelay <= 0) {
          op.stamina = Math.min(op.maxStamina, op.stamina + (hasStamin ? 36 : 26) * dt);
        }
      }
      if (op.stamina <= 0.01) op.sprintExhausted = true;
      if (op.stamina >= 20) op.sprintExhausted = false;

      const walkSpd = op.isSprinting
        ? baseSpd * SPRINT_MULT
        : op.isCrouching
          ? baseSpd * CROUCH_MULT
          : c.ads
            ? baseSpd * ADS_MULT
            : baseSpd;

      const wishX = fwdX * c.moveForward + rightX * c.moveStrafe;
      const wishZ = fwdZ * c.moveForward + rightZ * c.moveStrafe;
      const wishMag = Math.hypot(wishX, wishZ);
      const tx = wishMag > 0.05 ? (wishX / wishMag) * walkSpd : 0;
      const tz = wishMag > 0.05 ? (wishZ / wishMag) * walkSpd : 0;
      const resp = op.isGrounded ? (wishMag > 0.05 ? 18 : 15) : 5.5;
      const blend = 1 - Math.exp(-resp * dt);
      op.vel.x += (tx - op.vel.x) * blend;
      op.vel.z += (tz - op.vel.z) * blend;

      if (jumpPress && op.isGrounded) {
        if (headroom) op.isCrouching = false;
        op.vel.y = JUMP_VELOCITY;
        op.isGrounded = false;
      }
    } else {
      const slInit = (hasStamin ? SLIDE_INIT_SPEED_STAMIN : SLIDE_INIT_SPEED) * cloakBoost;
      const slEnd = baseSpd * CROUCH_MULT;
      const slProg = Math.max(0, Math.min(1, 1 - op.slideTimer / SLIDE_DURATION));
      const expFloor = Math.exp(-2.8);
      const slRatio = (Math.exp(-2.8 * slProg) - expFloor) / (1 - expFloor);
      const slSpd = slEnd + (slInit - slEnd) * slRatio;
      const stX = op.slideDirX - op.slideDirZ * c.moveStrafe * 0.25;
      const stZ = op.slideDirZ + op.slideDirX * c.moveStrafe * 0.25;
      const stLen = Math.max(1e-4, Math.hypot(stX, stZ));
      op.vel.x = (stX / stLen) * slSpd;
      op.vel.z = (stZ / stLen) * slSpd;
    }

    // Gravity + 3D Height-Aware Move & Collide
    op.vel.y += GRAVITY * dt;
    const oldX = op.pos.x;
    const oldZ = op.pos.z;
    const pHeight = op.isSliding ? SLIDE_HEIGHT : op.isCrouching ? CROUCH_HEIGHT : STANDING_HEIGHT;
    this.moveAndCollide3D(op, op.vel.x * dt, op.vel.y * dt, op.vel.z * dt, pHeight, colliders);
    op.zone = getZoneAt(op.pos.x, op.pos.z);

    const disp = Math.hypot(op.pos.x - oldX, op.pos.z - oldZ);
    const cmdMag = Math.hypot(c.moveForward, c.moveStrafe);
    if (cmdMag > 0.25 && disp / Math.max(1e-4, dt) < 0.8) {
      op.stuckLevel = Math.min(1, op.stuckLevel + dt * 1.2);
    } else {
      op.stuckLevel = Math.max(0, op.stuckLevel - dt * 2.5);
    }

    // Weapon Switch
    if (c.switchWeapon && op.switchCooldown <= 0 && op.weapons.length > 1) {
      op.activeWeaponIndex = (op.activeWeaponIndex + 1) % op.weapons.length;
      op.reloadTimer = 0;
      op.switchCooldown = 0.55;
    }

    // Reloading
    const curW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
    const magMax = getWeaponMagSize(curW);
    if (op.reloadTimer > 0) {
      op.reloadTimer = Math.max(0, op.reloadTimer - dt);
      if (op.reloadTimer <= 0) {
        const need = Math.max(0, magMax - curW.ammoInMag);
        const take = Math.min(need, curW.reserveAmmo);
        curW.ammoInMag += take;
        curW.reserveAmmo -= take;
      }
    } else if (curW.reserveAmmo > 0 && ((c.reload && curW.ammoInMag < magMax) || (c.fire && curW.ammoInMag <= 0))) {
      const reloadMult = op.perks.has('speed_cola') ? 0.5 : 1.0;
      op.reloadTimer = WEAPONS[curW.id].reloadTime * reloadMult;
    }

    // Firing (exact 3D raycast through ZombieManager!)
    if (c.fire && op.fireCooldown <= 0 && op.reloadTimer <= 0 && curW.ammoInMag >= 1) {
      const spec = WEAPONS[curW.id];
      const papTier = getWeaponPapTier(curW);
      const rpm = getWeaponRpm(curW) * (op.perks.has('double_tap') ? 1.33 : 1.0);
      op.fireCooldown = 60 / Math.max(30, rpm);
      curW.ammoInMag -= 1;

      const dsh = op.perks.has('deadshot');
      const spread = (c.ads ? spec.adsSpread : spec.hipSpread) * (dsh ? 0.6 : 1.0);
      const effYaw = op.yaw + (Math.random() - 0.5) * spread * 1.1;
      const effPitch = Math.max(-1.4, Math.min(1.4, op.pitch + (Math.random() - 0.5) * spread * 1.1));
      const cosP = Math.cos(effPitch);
      const dir = this.tmpDir.set(-Math.sin(effYaw) * cosP, Math.sin(effPitch), -Math.cos(effYaw) * cosP);
      const origin = this.tmpOrigin.set(op.pos.x, op.pos.y + this.getEyeOffset(op), op.pos.z);

      const baseDmg =
        getWeaponDamage(curW) *
        (op.perks.has('double_tap') && spec.weaponClass !== 'wonder_thunder' ? 2.0 : 1.0);
      const pen = papTier > 0 ? spec.papPenetration : spec.penetration;
      const res = ctx.zombies.damageZombieByRay(
        origin,
        dir,
        spec.range,
        baseDmg * Math.max(1, spec.pellets * 0.65),
        spec.headshotMultiplier,
        pen,
        ctx.instaKill,
        ctx.doublePoints,
        colliders,
        dsh
      );

      op.muzzleFlashTimer = 0.055;
      op.muzzleFlashMesh.visible = true;
      const tracerEnd = res.hitPoint ?? this.tmpEnd.copy(origin).addScaledVector(dir, Math.min(24, spec.range));
      ctx.vfx.spawnTracer(origin, tracerEnd, papTier > 0 ? 0xc084fc : 0xffe6a3);

      for (const hit of res.results) {
        op.points += hit.pointsAwarded;
        if (hit.killed) {
          op.kills++;
          if (hit.isHeadshot) op.headshots++;
          op.fieldCharge = Math.min(1.0, op.fieldCharge + 0.09);
          ctx.onAIKill?.(hit.isHeadshot);
          ctx.powerUps.maybeDrop(hit.zombie.position);
        }
      }
      op.pitch = Math.max(-0.85, Math.min(0.65, op.pitch + spec.recoilPitch * 0.18 * (dsh ? 0.6 : 1.0)));
    }

    // Melee Knife
    if (c.knife && op.knifeCooldown <= 0) {
      op.knifeCooldown = 0.52;
      const origin = this.tmpOrigin.set(op.pos.x, op.pos.y + this.getEyeOffset(op), op.pos.z);
      const dir = this.tmpDir.set(fwdX, 0, fwdZ);
      const mResList = ctx.zombies.damageZombiesInCone(
        origin,
        dir,
        2.45,
        0.45,
        150,
        ctx.instaKill,
        ctx.doublePoints,
        1
      );
      for (const mRes of mResList) {
        op.points += mRes.pointsAwarded;
        if (mRes.killed) {
          op.kills++;
          op.fieldCharge = Math.min(1.0, op.fieldCharge + 0.12);
          ctx.onAIKill?.(false);
          ctx.powerUps.maybeDrop(mRes.zombie.position);
        }
      }
    }

    // Frag Grenade
    if (c.grenade && op.grenadeCooldown <= 0 && op.grenades >= 1) {
      op.grenades--;
      op.grenadeCooldown = 2.4;
      const gPos = this.tmpGrenadePos.set(op.pos.x + fwdX * 4.5, 0.2, op.pos.z + fwdZ * 4.5);
      const gRes = ctx.zombies.damageZombiesInRadius(gPos, 5.2, 1150, ctx.instaKill, ctx.doublePoints, false, 8.0);
      for (const r of gRes) {
        if (r.killed) {
          op.kills++;
          op.points += r.pointsAwarded;
          op.fieldCharge = Math.min(1.0, op.fieldCharge + 0.08);
          ctx.onAIKill?.(false);
          ctx.powerUps.maybeDrop(r.zombie.position);
        }
      }
      ctx.vfx.spawnExplosion(gPos, 4.2, 0xff6a1a);
    }

    // Monkey Bomb (thrown from operator eye along facing vector — never clipped through walls!)
    if (monkeyPress && op.monkeyBombs >= 1 && !ctx.monkeyBombActive) {
      op.monkeyBombs--;
      const throwOrigin = new THREE.Vector3(op.pos.x, op.pos.y + this.getEyeOffset(op) - 0.15, op.pos.z);
      const throwDir = new THREE.Vector3(fwdX, 0.25, fwdZ).normalize();
      ctx.onMonkeyThrown(throwOrigin, throwDir);
    }

    // Field Upgrade (100% Neural Output #15 — level-triggered since fieldCharge immediately resets to 0!)
    if (c.fieldUpgrade && op.fieldCharge >= 1.0) {
      this.activateFieldUpgrade(op, ctx);
    }

    // Continuous Teammate Revive Channel when pressing Interact near a downed (non-bled-out) squadmate
    if (c.interact) {
      let revivedSomeone = false;
      for (const mate of this.operators) {
        if (mate === op || !mate.isDowned || mate.isBledOut) continue;
        if (Math.hypot(mate.pos.x - op.pos.x, mate.pos.z - op.pos.z) <= REVIVE_REACH) {
          mate.beingRevivedThisFrame = true;
          mate.reviveProgress = Math.min(1, mate.reviveProgress + dt / REVIVE_CHANNEL_TIME);
          revivedSomeone = true;
          if (mate.reviveProgress >= 1) {
            this.completeRevive(op, mate, ctx);
          }
          break;
        }
      }

      if (!revivedSomeone && op.interactCooldown <= 0) {
        this.executeOperatorInteraction(op, ctx);
      }
    }
  }

  private activateFieldUpgrade(op: SquadOperator, ctx: SquadStepContext): void {
    op.fieldCharge = 0;
    switch (op.meta.fieldUpgrade) {
      case 'aether_shroud':
        op.fieldActiveTimer = 5.0;
        ctx.onAnnounce(`${op.meta.callsign} // AETHER SHROUD`, 'Phase Cloak Active (5s)', 'cyan');
        break;
      case 'healing_aura': {
        op.fieldActiveTimer = 2.5;
        let revived = 0;
        for (const mate of this.operators) {
          if (mate.isDowned && !mate.isBledOut && Math.hypot(mate.pos.x - op.pos.x, mate.pos.z - op.pos.z) <= 14.0) {
            this.completeRevive(op, mate, ctx);
            revived++;
          } else if (!mate.isDowned) {
            mate.hp = mate.maxHp;
            if (mate.isHuman) this.humanHealToFull = true;
          }
        }
        ctx.onAnnounce(
          `${op.meta.callsign} // HEALING AURA`,
          revived > 0 ? `Squad Healed + ${revived} Instant Revive!` : 'Squad Restored to Full HP',
          'green'
        );
        break;
      }
      case 'frenzied_guard':
        op.fieldActiveTimer = 7.0;
        op.armor = op.maxArmor;
        ctx.onAnnounce(`${op.meta.callsign} // FRENZIED GUARD`, 'Full Armor + Squad Aggro Taunt (7s)', 'gold');
        break;
      case 'energy_mine':
        op.fieldActiveTimer = 2.8;
        op.energyMinePos.copy(op.pos);
        op.energyMinePulsesLeft = 3;
        op.energyMinePulseTimer = 0.05;
        ctx.onAnnounce(`${op.meta.callsign} // TESLA ENERGY MINE`, '3-Pulse Arc Blast Deployed', 'cyan');
        break;
    }
  }

  private completeRevive(rescuer: SquadOperator, target: SquadOperator, ctx: SquadStepContext): void {
    target.isDowned = false;
    target.isBledOut = false;
    target.hp = target.maxHp;
    target.hitGraceTimer = 1.5;
    target.bleedoutTimer = BLEEDOUT_DURATION;
    target.reviveProgress = 0;
    target.beingRevivedThisFrame = false;
    if (target.isHuman) {
      this.humanRevived = true;
      this.humanHealToFull = true;
    }
    rescuer.revives++;
    this.awardOperatorPoints(rescuer, 250);
    rescuer.fieldCharge = Math.min(1.0, rescuer.fieldCharge + 0.25);
    ctx.onAnnounce(`${target.meta.callsign} REVIVED`, `Saved by ${rescuer.meta.callsign}`, 'green');
  }

  private computeOperatorPrompt(op: SquadOperator, ctx: SquadStepContext): SensorActivePrompt {
    const none: SensorActivePrompt = { kind: 'none', canAfford: false, cost: 0, weaponDelta: 0 };

    // 1. Downed (non-bled-out) teammate revive priority
    for (const mate of this.operators) {
      if (mate === op || !mate.isDowned || mate.isBledOut) continue;
      if (Math.hypot(mate.pos.x - op.pos.x, mate.pos.z - op.pos.z) <= REVIVE_REACH) {
        return { kind: 'revive', canAfford: true, cost: 0, weaponDelta: 0, label: `Revive ${mate.meta.callsign}` };
      }
    }

    // 2. Relays
    if (ctx.powerOn) {
      for (const r of this.relays) {
        if (r.state === 'ready' && r.def.zone === op.zone && Math.hypot(r.def.x - op.pos.x, r.def.z - op.pos.z) <= 2.9) {
          return { kind: 'relay', canAfford: true, cost: 0, weaponDelta: 0, label: r.def.name };
        }
      }
    }

    // 3. Power Switch
    if (!ctx.powerOn && op.zone === MAP_DATA.powerSwitch.zone) {
      if (Math.hypot(MAP_DATA.powerSwitch.x - op.pos.x, MAP_DATA.powerSwitch.z - op.pos.z) <= 2.9) {
        return { kind: 'power', canAfford: true, cost: 0, weaponDelta: 0, label: 'Power Switch' };
      }
    }

    // 4. Doors
    const reachable = new Set<ZoneId>(ctx.unlockedZones);
    reachable.add(op.zone);
    for (const d of ctx.builtMap.doors) {
      if (d.isOpen) continue;
      if (!reachable.has(d.def.connects[0]) && !reachable.has(d.def.connects[1])) continue;
      if (Math.hypot(d.def.x - op.pos.x, d.def.z - op.pos.z) <= 3.15) {
        return { kind: 'door', canAfford: op.points >= d.def.cost, cost: d.def.cost, weaponDelta: 0, label: d.def.name };
      }
    }

    // 5. Corridor Traps (zone-checked & Power-gated — never triggered through walls!)
    if (ctx.powerOn) {
      for (const tr of this.traps) {
        if (
          tr.def.zone === op.zone &&
          tr.activeTimer <= 0 &&
          tr.cooldownTimer <= 0 &&
          Math.hypot(tr.def.switchX - op.pos.x, tr.def.switchZ - op.pos.z) <= 2.8
        ) {
          return { kind: 'corridor_trap', canAfford: op.points >= tr.def.cost, cost: tr.def.cost, weaponDelta: 0, label: tr.def.name };
        }
      }
    }

    // 6. Pack-a-Punch
    const activeW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
    const papTier = getWeaponPapTier(activeW);
    if (ctx.powerOn && op.zone === MAP_DATA.packAPunch.zone && papTier < 3) {
      if (Math.hypot(MAP_DATA.packAPunch.x - op.pos.x, MAP_DATA.packAPunch.z - op.pos.z) <= 2.9) {
        const cost = getPapNextCost(activeW) ?? 5000;
        return { kind: 'pap', canAfford: op.points >= cost, cost, weaponDelta: 0.1, label: 'Pack-a-Punch' };
      }
    }

    // 7. Perks
    for (const pm of MAP_DATA.perkMachines) {
      if (op.perks.has(pm.id) || pm.zone !== op.zone) continue;
      const spec = PERKS[pm.id];
      if (spec.requiresPower && !ctx.powerOn) continue;
      if (Math.hypot(pm.x - op.pos.x, pm.z - op.pos.z) <= 2.85) {
        return { kind: 'perk', canAfford: op.points >= spec.cost, cost: spec.cost, weaponDelta: 0, label: spec.name };
      }
    }

    // 8. Armor / Tactical Bench
    for (const bench of MAP_DATA.armorBenches) {
      if (bench.zone !== op.zone) continue;
      if (Math.hypot(bench.x - op.pos.x, bench.z - op.pos.z) <= 2.85 && (op.armor < op.maxArmor || op.monkeyBombs < 2)) {
        return { kind: 'armor_bench', canAfford: op.points >= 1000, cost: 1000, weaponDelta: 0, label: 'Armor Bench' };
      }
    }

    // 9. Wall-Buy
    const curPwr = getWeaponPower(activeW.id, papTier);
    for (const wb of MAP_DATA.wallBuys) {
      if (wb.zone !== op.zone) continue;
      if (Math.hypot(wb.x - op.pos.x, wb.z - op.pos.z) <= 2.85) {
        const owned = op.weapons.some((w) => w.id === wb.weaponId);
        if (owned) {
          const cost = Math.round(wb.cost * 0.5);
          return { kind: 'ammo_refill', canAfford: op.points >= cost, cost, weaponDelta: 0, label: 'Wall Ammo' };
        }
        const candPwr = getWeaponPower(wb.weaponId, 0);
        const maxSlots = op.perks.has('mule_kick') ? 3 : 2;
        const delta = op.weapons.length < maxSlots ? Math.max(0.25, candPwr - curPwr) : candPwr - curPwr;
        return { kind: 'wallbuy_gun', canAfford: op.points >= wb.cost, cost: wb.cost, weaponDelta: delta, label: WEAPONS[wb.weaponId].name };
      }
    }

    // 10. Ammo Cache
    for (const ac of MAP_DATA.ammoCaches) {
      if (ac.zone !== op.zone) continue;
      if (Math.hypot(ac.x - op.pos.x, ac.z - op.pos.z) <= 2.85) {
        const cost = getAmmoCacheCost(activeW);
        return { kind: 'ammo_refill', canAfford: op.points >= cost, cost, weaponDelta: 0, label: 'Ammo Cache' };
      }
    }

    return none;
  }

  private executeOperatorInteraction(op: SquadOperator, ctx: SquadStepContext): void {
    const pr = this.computeOperatorPrompt(op, ctx);
    if (pr.kind === 'none' || !pr.canAfford) return;

    op.interactCooldown = 0.55;

    if (pr.kind === 'relay') {
      const r = this.relays.find(
        (x) => x.state === 'ready' && x.def.zone === op.zone && Math.hypot(x.def.x - op.pos.x, x.def.z - op.pos.z) <= 2.9
      );
      if (r) this.startRelayCharge(r, ctx);
      return;
    }

    if (pr.kind === 'power') {
      ctx.onPowerActivated();
      return;
    }

    if (pr.kind === 'door') {
      const door = ctx.builtMap.doors.find(
        (d) => !d.isOpen && Math.hypot(d.def.x - op.pos.x, d.def.z - op.pos.z) <= 3.15
      );
      if (door && op.points >= door.def.cost) {
        op.points -= door.def.cost;
        ctx.onDoorOpened(door.def.id);
      }
      return;
    }

    if (pr.kind === 'corridor_trap') {
      const tr = this.traps.find(
        (t) =>
          ctx.powerOn &&
          t.def.zone === op.zone &&
          t.activeTimer <= 0 &&
          t.cooldownTimer <= 0 &&
          Math.hypot(t.def.switchX - op.pos.x, t.def.switchZ - op.pos.z) <= 2.8
      );
      if (tr && op.points >= tr.def.cost) {
        op.points -= tr.def.cost;
        this.activateCorridorTrap(tr, ctx);
      }
      return;
    }

    if (pr.kind === 'pap') {
      const activeW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
      const tier = getWeaponPapTier(activeW);
      const cost = getPapNextCost(activeW);
      if (cost !== null && op.points >= cost) {
        op.points -= cost;
        const nextTier = Math.min(3, tier + 1) as 1 | 2 | 3;
        activeW.upgraded = true;
        activeW.papTier = nextTier;
        activeW.ammoInMag = getWeaponMagSize(activeW);
        activeW.reserveAmmo = getWeaponMaxReserve(activeW);
      }
      return;
    }

    if (pr.kind === 'perk') {
      const pm = MAP_DATA.perkMachines.find(
        (p) => !op.perks.has(p.id) && p.zone === op.zone && Math.hypot(p.x - op.pos.x, p.z - op.pos.z) <= 2.85
      );
      if (pm && op.points >= PERKS[pm.id].cost) {
        op.points -= PERKS[pm.id].cost;
        op.perks.add(pm.id);
        if (pm.id === 'juggernog') {
          const juggHp = this.difficulty === 'hardcore' ? 200 : 250;
          op.maxHp = juggHp;
          op.hp = juggHp;
        } else if (pm.id === 'stamin_up') {
          op.maxStamina = 200;
          op.stamina = 200;
        }
      }
      return;
    }

    if (pr.kind === 'armor_bench') {
      if (op.points >= 1000) {
        op.points -= 1000;
        if (op.armor < op.maxArmor) {
          op.armor = op.maxArmor;
        } else {
          op.monkeyBombs = 2;
        }
      }
      return;
    }

    if (pr.kind === 'wallbuy_gun' || pr.kind === 'ammo_refill') {
      const wb = MAP_DATA.wallBuys.find(
        (w) => w.zone === op.zone && Math.hypot(w.x - op.pos.x, w.z - op.pos.z) <= 2.85
      );
      if (wb) {
        const ownedIdx = op.weapons.findIndex((w) => w.id === wb.weaponId);
        if (ownedIdx >= 0) {
          const cost = Math.round(wb.cost * 0.5);
          if (op.points >= cost) {
            op.points -= cost;
            op.weapons[ownedIdx].reserveAmmo = getWeaponMaxReserve(op.weapons[ownedIdx]);
          }
        } else if (op.points >= wb.cost) {
          op.points -= wb.cost;
          const fresh = createWeaponInstance(wb.weaponId as WeaponId);
          const maxSlots = op.perks.has('mule_kick') ? 3 : 2;
          if (op.weapons.length < maxSlots) {
            op.weapons.push(fresh);
            op.activeWeaponIndex = op.weapons.length - 1;
          } else {
            op.weapons[op.activeWeaponIndex] = fresh;
          }
          op.reloadTimer = 0;
        }
      } else {
        const activeW = op.weapons[op.activeWeaponIndex] ?? op.weapons[0];
        const cost = getAmmoCacheCost(activeW);
        if (op.points >= cost) {
          op.points -= cost;
          activeW.reserveAmmo = getWeaponMaxReserve(activeW);
        }
      }
    }
  }

  // ==========================================================================
  // 3-Step Mission Relays, Warden Boss, Corridor Traps & Boss Hazard Rings
  // ==========================================================================

  private getMissionTargetPosition(ctx: SquadStepContext): { x: number; z: number } | null {
    if (!ctx.powerOn) {
      return { x: MAP_DATA.powerSwitch.x, z: MAP_DATA.powerSwitch.z };
    }
    const charging = this.relays.find((r) => r.state === 'charging');
    if (charging) return { x: charging.def.x, z: charging.def.z };
    const ready = this.relays.find((r) => r.state === 'ready');
    if (ready) return { x: ready.def.x, z: ready.def.z };
    const boss = ctx.zombies.zombies.find((z) => !z.countedDead && z.state !== 'dying' && z.isBoss);
    if (boss) return { x: boss.position.x, z: boss.position.z };
    return { x: 0, z: -35.5 }; // North Reactor Yard center
  }

  private startRelayCharge(relay: OverrideRelayRuntime, ctx: SquadStepContext): void {
    relay.state = 'charging';
    relay.progress = 0;
    this.relayBossCount++;
    const bossKind: BossKind | null =
      this.relayBossCount === 2 ? 'panzer_soldat' : this.relayBossCount === 3 ? 'tesla_abomination' : null;
    ctx.zombies.spawnAmbushWave(relay.def.zone, new THREE.Vector3(relay.def.x, 0, relay.def.z), 6, bossKind);
    ctx.onAnnounce(
      `OVERLOADING ${relay.def.name.toUpperCase()}`,
      bossKind ? 'Ambush Wave + Boss Guardian Inbound!' : 'Hold Sector for 10 Seconds!',
      'cyan'
    );
  }

  private updateMissionAndRelays(ctx: SquadStepContext): void {
    if (ctx.powerOn && this.missionStage === 0) {
      this.missionStage = 1;
      for (const r of this.relays) {
        if (r.state === 'locked') r.state = 'ready';
      }
    }

    let allDone = true;
    for (const r of this.relays) {
      if (r.state === 'charging') {
        const defenderNearby = this.operators.some(
          (op) => !op.isDowned && Math.hypot(op.pos.x - r.def.x, op.pos.z - r.def.z) <= 10.5
        );
        if (defenderNearby) {
          r.progress = Math.min(1, r.progress + ctx.dt / r.def.chargeDuration);
          if (r.progress >= 1) {
            r.state = 'done';
            for (const op of this.operators) {
              this.awardOperatorPoints(op, 1000);
              op.fieldCharge = Math.min(1, op.fieldCharge + 0.35);
            }
            ctx.onAnnounce(`${r.def.name.toUpperCase()} OVERLOADED`, '+1000 Squad Essence', 'green');
          }
        }
      }
      if (r.state !== 'done') allDone = false;
      this.syncRelayVisual(r, ctx.dt);
    }

    if (allDone && this.missionStage === 1) {
      this.missionStage = 2;
      if (!this.wardenSpawned) {
        this.wardenSpawned = true;
        // Open Reactor Yard bulkhead if still closed so the squad can engage The Lazarus Warden!
        const ryDoor = ctx.builtMap.doors.find((d) => d.def.id === 'door_generator_reactor');
        if (ryDoor && !ryDoor.isOpen) {
          ctx.onDoorOpened(ryDoor.def.id);
        }
        ctx.unlockedZones.add('reactor_yard');
        const centroid = this.getSquadCentroid(this.tmpOrigin);
        ctx.zombies.spawnBoss('lazarus_warden', centroid, ctx.unlockedZones, {
          pos: new THREE.Vector3(0, 0, -38.5),
          zone: 'reactor_yard',
        });
        ctx.onAnnounce(
          'THE LAZARUS WARDEN HAS AWAKENED',
          '3-Phase Raid Boss Active in North Reactor Yard!',
          'blood'
        );
      }
    }

    if (this.missionStage === 2 && this.wardenSpawned && !this.missionCompleted) {
      const wardenAlive = ctx.zombies.zombies.some(
        (z) => z.kind === 'lazarus_warden' && !z.countedDead && z.state !== 'dying'
      );
      if (!wardenAlive) {
        this.missionCompleted = true;
        this.missionStage = 3;
        for (const op of this.operators) {
          this.awardOperatorPoints(op, 5000);
          op.hp = op.maxHp;
          op.armor = op.maxArmor;
          if (op.isHuman) {
            this.humanHealToFull = true;
            this.humanArmorRefilled = true;
          }
        }
        ctx.onMissionComplete();
      }
    }
  }

  private activateCorridorTrap(tr: CorridorTrapRuntime, ctx: SquadStepContext): void {
    tr.activeTimer = tr.def.duration;
    tr.beamGroup.visible = true;
    tr.switchLedMat.color.setHex(0x38bdf8);
    tr.switchLedMat.emissive.setHex(0x38bdf8);
    ctx.onAnnounce(`${tr.def.name.toUpperCase()} ENGAGED`, '14s High-Voltage Chokepoint Active', 'cyan');
  }

  private updateCorridorTraps(ctx: SquadStepContext): void {
    for (const tr of this.traps) {
      if (tr.activeTimer > 0) {
        tr.activeTimer = Math.max(0, tr.activeTimer - ctx.dt);
        const kills = ctx.zombies.fryZombiesInBox(
          tr.def.minX,
          tr.def.maxX,
          tr.def.minZ,
          tr.def.maxZ,
          ctx.dt,
          ctx.doublePoints
        );
        if (kills.length > 0) {
          ctx.onTrapKills?.(kills.length);
        }
        for (const k of kills) {
          ctx.powerUps.maybeDrop(k.zombie.position);
          for (const op of this.operators) {
            this.awardOperatorPoints(op, Math.round(k.pointsAwarded * 0.25));
          }
        }
        tr.beamGroup.rotation.y = Math.sin(performance.now() * 0.03) * 0.04;
        if (tr.activeTimer <= 0) {
          tr.cooldownTimer = tr.def.cooldown;
          tr.beamGroup.visible = false;
          tr.switchLedMat.color.setHex(0xef4444);
          tr.switchLedMat.emissive.setHex(0xef4444);
        }
      } else if (tr.cooldownTimer > 0) {
        tr.cooldownTimer = Math.max(0, tr.cooldownTimer - ctx.dt);
        if (tr.cooldownTimer <= 0) {
          tr.switchLedMat.color.setHex(0x22c55e);
          tr.switchLedMat.emissive.setHex(0x22c55e);
        }
      }
    }
  }

  private spawnHazardVisual(
    kind: 'plasma_pillar' | 'shockwave_ring',
    x: number,
    z: number,
    maxRadius: number,
    duration: number
  ): void {
    const geom =
      kind === 'plasma_pillar'
        ? new THREE.RingGeometry(maxRadius * 0.15, maxRadius, 32)
        : new THREE.RingGeometry(0.75, 1.0, 40);
    const mat = new THREE.MeshBasicMaterial({
      color: kind === 'plasma_pillar' ? 0xff4500 : 0x38bdf8,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, 0.08, z);
    this.scene.add(mesh);
    this.hazards.push({
      data: {
        id: this.nextHazardId++,
        kind,
        x,
        z,
        radius: maxRadius,
        currentRadius: kind === 'plasma_pillar' ? maxRadius : 0.5,
        progress: 0,
        jumpable: kind === 'shockwave_ring',
      },
      duration,
      elapsed: 0,
      maxRadius,
      mesh,
      mat,
    });
  }

  private updateHazards(dt: number): void {
    for (let i = this.hazards.length - 1; i >= 0; i--) {
      const h = this.hazards[i];
      h.elapsed += dt;
      const p = Math.min(1, h.elapsed / Math.max(0.05, h.duration));
      h.data.progress = p;
      if (h.data.kind === 'shockwave_ring') {
        const r = Math.max(0.5, p * h.maxRadius);
        h.data.currentRadius = r;
        h.mesh.scale.setScalar(r);
        h.mat.opacity = (1 - p * 0.5) * 0.72;
      } else {
        h.mat.opacity = 0.25 + p * 0.65;
        h.mat.color.setHex(p > 0.75 ? 0xff1122 : 0xff6a00);
      }
      if (h.elapsed >= h.duration) {
        this.scene.remove(h.mesh);
        h.mesh.geometry.dispose();
        h.mat.dispose();
        this.hazards.splice(i, 1);
      }
    }
  }

  // ==========================================================================
  // 3D Height-Aware Collisions (exact parity with PlayerController.ts)
  // ==========================================================================

  private getEyeOffset(op: SquadOperator): number {
    if (op.isDowned) return PLAYER_DOWNED_EYE_OFFSET;
    if (op.isSliding) return PLAYER_SLIDE_EYE_OFFSET;
    if (op.isCrouching) return PLAYER_CROUCH_EYE_OFFSET;
    return PLAYER_EYE_OFFSET;
  }

  private hasHeadroomToStand(op: SquadOperator, colliders: AABB[]): boolean {
    if (op.pos.y + STANDING_HEIGHT > CEILING_Y) return false;
    const r = PLAYER_RADIUS - 0.02;
    const minY = op.pos.y + SLIDE_HEIGHT * 0.9;
    const maxY = op.pos.y + STANDING_HEIGHT;
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      if (
        op.pos.x + r > c.minX &&
        op.pos.x - r < c.maxX &&
        op.pos.z + r > c.minZ &&
        op.pos.z - r < c.maxZ &&
        maxY > c.minY &&
        minY < c.maxY
      ) {
        return false;
      }
    }
    return true;
  }

  private moveAndCollide3D(
    op: SquadOperator,
    dx: number,
    dy: number,
    dz: number,
    height: number,
    colliders: AABB[]
  ): void {
    const r = PLAYER_RADIUS;
    const minY = op.pos.y + 0.08;
    const maxY = op.pos.y + height - 0.04;

    const candX = op.pos.x + dx;
    let blockedX = false;
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      if (maxY <= c.minY || minY >= c.maxY) continue;
      if (candX + r > c.minX && candX - r < c.maxX && op.pos.z + r > c.minZ && op.pos.z - r < c.maxZ) {
        blockedX = true;
        break;
      }
    }
    if (!blockedX) op.pos.x = Math.max(-39.4, Math.min(25.4, candX));

    const candZ = op.pos.z + dz;
    let blockedZ = false;
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      if (maxY <= c.minY || minY >= c.maxY) continue;
      if (op.pos.x + r > c.minX && op.pos.x - r < c.maxX && candZ + r > c.minZ && candZ - r < c.maxZ) {
        blockedZ = true;
        break;
      }
    }
    if (!blockedZ) op.pos.z = Math.max(-45.4, Math.min(21.4, candZ));

    const prevY = op.pos.y;
    let ny = op.pos.y + dy;
    let grounded = ny <= 0;
    if (ny < 0) ny = 0;
    if (ny + height > CEILING_Y) ny = CEILING_Y - height;

    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      if (
        op.pos.x + r > c.minX + 0.01 &&
        op.pos.x - r < c.maxX - 0.01 &&
        op.pos.z + r > c.minZ + 0.01 &&
        op.pos.z - r < c.maxZ - 0.01 &&
        ny + height > c.minY &&
        ny < c.maxY
      ) {
        if (dy <= 0 && prevY >= c.maxY - 0.16) {
          ny = c.maxY;
          grounded = true;
        } else if (dy > 0 && prevY + height <= c.minY + 0.16) {
          ny = Math.max(0, c.minY - height);
        }
      }
    }
    op.pos.y = ny;
    op.isGrounded = grounded;
    if (grounded && op.vel.y < 0) op.vel.y = 0;
  }

  // ==========================================================================
  // 3D Procedural Operator Meshes, Relays & Traps
  // ==========================================================================

  private createOperator(meta: SquadRoleMeta, brain: NeuralNet): SquadOperator {
    const root = new THREE.Group();
    const bodyPivot = new THREE.Group();
    root.add(bodyPivot);

    const armorMat = new THREE.MeshStandardMaterial({
      color: 0x1e2530,
      roughness: 0.55,
      metalness: 0.45,
    });
    const accentMat = new THREE.MeshStandardMaterial({
      color: meta.colorNum,
      emissive: meta.colorNum,
      emissiveIntensity: 2.2,
      roughness: 0.25,
      metalness: 0.3,
    });
    const gunMat = new THREE.MeshStandardMaterial({
      color: 0x111317,
      roughness: 0.35,
      metalness: 0.85,
    });

    const torso = new THREE.Mesh(new THREE.BoxGeometry(0.52, 0.66, 0.3), armorMat);
    torso.position.y = 1.08;
    bodyPivot.add(torso);

    // Glowing squad shoulder beacon
    const beacon = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.1, 0.33), accentMat);
    beacon.position.y = 1.36;
    bodyPivot.add(beacon);

    const headMesh = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.32, 0.32), armorMat);
    headMesh.position.y = 1.62;
    const visor = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.1, 0.05), accentMat);
    visor.position.set(0, 0.02, -0.15);
    headMesh.add(visor);
    bodyPivot.add(headMesh);

    const leftArm = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.56, 0.14), armorMat);
    leftArm.position.set(-0.34, 1.06, -0.12);
    bodyPivot.add(leftArm);

    const rightArm = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.56, 0.14), armorMat);
    rightArm.position.set(0.34, 1.06, -0.18);
    const rifle = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.1, 0.72), gunMat);
    rifle.position.set(-0.08, -0.14, -0.34);
    rightArm.add(rifle);
    bodyPivot.add(rightArm);

    const leftLeg = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.74, 0.18), armorMat);
    leftLeg.position.set(-0.14, 0.37, 0);
    bodyPivot.add(leftLeg);

    const rightLeg = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.74, 0.18), armorMat);
    rightLeg.position.set(0.14, 0.37, 0);
    bodyPivot.add(rightLeg);

    const auraMat = new THREE.MeshBasicMaterial({
      color: meta.colorNum,
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const auraRing = new THREE.Mesh(new THREE.RingGeometry(0.45, 0.62, 24), auraMat);
    auraRing.rotation.x = -Math.PI / 2;
    auraRing.position.y = 0.05;
    root.add(auraRing);

    const muzzleMat = new THREE.MeshBasicMaterial({
      color: 0xffd27d,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const muzzleFlashMesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.16, 0), muzzleMat);
    muzzleFlashMesh.position.set(0.24, 1.0, -0.82);
    muzzleFlashMesh.visible = false;
    bodyPivot.add(muzzleFlashMesh);

    this.scene.add(root);

    return {
      meta,
      isHuman: false,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      yaw: 0,
      pitch: 0,
      hp: 100,
      maxHp: 100,
      armor: 0,
      maxArmor: MAX_ARMOR,
      hitGraceTimer: 0,
      damageCooldown: 10,
      stamina: 100,
      maxStamina: 100,
      sprintExhausted: false,
      sprintRegenDelay: 0,
      isGrounded: true,
      isSprinting: false,
      isCrouching: false,
      isSliding: false,
      slideTimer: 0,
      slideCooldown: 0,
      slideDirX: 0,
      slideDirZ: -1,
      phdBlastUsed: false,
      stuckLevel: 0,
      isDowned: false,
      isBledOut: false,
      bleedoutTimer: BLEEDOUT_DURATION,
      reviveProgress: 0,
      beingRevivedThisFrame: false,
      points: 500,
      kills: 0,
      headshots: 0,
      revives: 0,
      weapons: [createWeaponInstance('m1911')],
      activeWeaponIndex: 0,
      reloadTimer: 0,
      fireCooldown: 0,
      knifeCooldown: 0,
      interactCooldown: 0,
      grenadeCooldown: 0,
      switchCooldown: 0,
      grenades: 2,
      monkeyBombs: 0,
      perks: new Set<PerkId>(),
      zone: 'courtyard',
      fieldCharge: 0.25,
      fieldActiveTimer: 0,
      energyMinePulsesLeft: 0,
      energyMinePulseTimer: 0,
      energyMinePos: new THREE.Vector3(),
      brain,
      sensorBuf: new Float32Array(NN_INPUT_SIZE),
      control: emptyControl(),
      prevJump: false,
      prevCrouch: false,
      prevSprint: false,
      prevMonkey: false,
      prevField: false,
      activeTactics: [],
      thoughtSummary: '',
      mesh: root,
      bodyPivot,
      headMesh,
      leftArm,
      rightArm,
      leftLeg,
      rightLeg,
      auraRing,
      muzzleFlashMesh,
      muzzleFlashTimer: 0,
      animPhase: 0,
    };
  }

  private syncOperatorVisual(op: SquadOperator, dt: number): void {
    op.mesh.position.copy(op.pos);
    op.mesh.rotation.y = op.yaw;

    const spd = Math.hypot(op.vel.x, op.vel.z);
    if (spd > 0.25 && !op.isSliding && !op.isDowned) {
      op.animPhase += dt * (4.5 + spd * 1.15);
    }

    if (op.isDowned) {
      op.bodyPivot.position.y = -0.55;
      op.bodyPivot.rotation.x = 0.85;
    } else if (op.isSliding) {
      op.bodyPivot.position.y = -0.42;
      op.bodyPivot.rotation.x = -0.52;
    } else if (op.isCrouching) {
      op.bodyPivot.position.y = -0.35;
      op.bodyPivot.rotation.x = 0.12;
    } else {
      op.bodyPivot.position.y = 0;
      op.bodyPivot.rotation.x = 0;
    }

    const swing = spd > 0.25 && !op.isSliding && !op.isDowned ? Math.sin(op.animPhase) * 0.55 : 0;
    op.leftLeg.rotation.x = swing;
    op.rightLeg.rotation.x = -swing;
    op.leftArm.rotation.x = -0.55 - swing * 0.35;
    op.rightArm.rotation.x = -1.15 + op.pitch * 0.6;
    op.headMesh.rotation.x = op.pitch * 0.7;

    const ringScale = op.fieldActiveTimer > 0 ? 1.85 + Math.sin(performance.now() * 0.015) * 0.2 : op.isDowned ? 1.4 : 1.0;
    op.auraRing.scale.setScalar(ringScale);
    const mat = op.auraRing.material as THREE.MeshBasicMaterial;
    mat.color.setHex(op.isDowned ? 0xef4444 : op.meta.colorNum);
    mat.opacity = op.fieldActiveTimer > 0 ? 0.85 : op.isDowned ? 0.65 + Math.sin(performance.now() * 0.012) * 0.3 : 0.32;
  }

  private buildRelays(): void {
    for (const def of MAP_DATA.overrideRelays) {
      const group = new THREE.Group();
      group.position.set(def.x, 0, def.z);
      const baseMat = new THREE.MeshStandardMaterial({ color: 0x222933, roughness: 0.45, metalness: 0.75 });
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.7, 1.15, 10), baseMat);
      base.position.y = 0.575;
      group.add(base);

      const coreMat = new THREE.MeshStandardMaterial({
        color: 0xff2233,
        emissive: 0xff2233,
        emissiveIntensity: 2.2,
        roughness: 0.2,
        metalness: 0.4,
      });
      const coreMesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.38, 1), coreMat);
      coreMesh.position.y = 1.65;
      group.add(coreMesh);

      const beaconMat = new THREE.MeshBasicMaterial({
        color: 0xff2233,
        transparent: true,
        opacity: 0.42,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const beaconHalo = new THREE.Mesh(new THREE.RingGeometry(0.65, 1.05, 24), beaconMat);
      beaconHalo.rotation.x = -Math.PI / 2;
      beaconHalo.position.y = 0.08;
      group.add(beaconHalo);

      this.scene.add(group);
      this.relays.push({ def, state: 'locked', progress: 0, mesh: group, coreMesh, beaconMat });
    }
  }

  private syncRelayVisual(r: OverrideRelayRuntime, dt: number): void {
    r.coreMesh.rotation.y += dt * (r.state === 'charging' ? 4.2 : 1.1);
    const mat = r.coreMesh.material as THREE.MeshStandardMaterial;
    const hex =
      r.state === 'done'
        ? 0x22c55e
        : r.state === 'charging'
          ? 0x38bdf8
          : r.state === 'ready'
            ? 0xf59e0b
            : 0xef4444;
    mat.color.setHex(hex);
    mat.emissive.setHex(hex);
    mat.emissiveIntensity = r.state === 'charging' ? 3.5 + Math.sin(performance.now() * 0.015) * 1.2 : 2.0;
    r.beaconMat.color.setHex(hex);
    r.beaconMat.opacity = r.state === 'charging' ? 0.65 + Math.sin(performance.now() * 0.015) * 0.2 : r.state === 'done' ? 0.45 : 0.28;
  }

  private buildCorridorTraps(): void {
    for (const def of MAP_DATA.corridorTraps) {
      const group = new THREE.Group();
      const swMat = new THREE.MeshStandardMaterial({ color: 0x29323e, roughness: 0.4, metalness: 0.8 });
      const swBox = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.62, 0.26), swMat);
      swBox.position.set(def.switchX, 1.35, def.switchZ);
      group.add(swBox);

      const switchLedMat = new THREE.MeshStandardMaterial({
        color: 0x22c55e,
        emissive: 0x22c55e,
        emissiveIntensity: 3.0,
        roughness: 0.2,
      });
      const switchLed = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.3), switchLedMat);
      switchLed.position.set(def.switchX, 1.56, def.switchZ);
      group.add(switchLed);

      const beamGroup = new THREE.Group();
      const cx = (def.minX + def.maxX) * 0.5;
      const cz = (def.minZ + def.maxZ) * 0.5;
      beamGroup.position.set(cx, 0, cz);
      const beamMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.72,
      });
      for (let b = 0; b < 4; b++) {
        const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 3.4, 8), beamMat);
        beam.position.set(0, 1.7, -1.2 + b * 0.8);
        beamGroup.add(beam);
      }
      beamGroup.visible = false;
      group.add(beamGroup);

      this.scene.add(group);
      this.traps.push({ def, activeTimer: 0, cooldownTimer: 0, mesh: group, beamGroup, switchLedMat });
    }
  }
}
