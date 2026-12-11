import * as THREE from 'three';
import { createWeaponInstance, WEAPONS } from '../config/weapons';
import type {
  AABB,
  DifficultyMode,
  GameSettings,
  PerkId,
  PlayerState,
  Vec3,
} from '../types';
import type { AIControlOutput } from '../ai/types';
import { AI_PITCH_DAMPING } from '../ai/Sensors';

export interface PlayerInputFrame {
  wantsFire: boolean;
  fireJustPressed: boolean;
  wantsReload: boolean;
  wantsKnife: boolean;
  wantsInteract: boolean;
  interactHeld: boolean;
  wantsGrenadeHold: boolean;
  grenadeReleased: boolean;
  wantsMonkeyBomb: boolean;
  slideJustStarted: boolean;
  switchSlot: number | null;
  scrollDir: number;
  wantsPause: boolean;
  wantsToggleMinimap: boolean;
}

const PLAYER_RADIUS = 0.38;
const STANDING_HEIGHT = 1.85;
const CROUCH_HEIGHT = 1.2;
const SLIDE_HEIGHT = 1.05;
const DOWNED_HEIGHT = 0.7;

const STANDING_EYE = 1.65;
const CROUCH_EYE = 1.05;
const SLIDE_EYE = 0.82;
const DOWNED_EYE = 0.55;

const CEILING_Y = 4.6;
const GRAVITY = -17.0;
const JUMP_VELOCITY = 5.85;

const BASE_WALK_SPEED = 5.15;
const SPRINT_SPEED_MULT = 1.52;
const ADS_SPEED_MULT = 0.62;
const CROUCH_SPEED_MULT = 0.6;
const DOWNED_SPEED = 1.35;

const SLIDE_INITIAL_SPEED = 10.6;
const SLIDE_INITIAL_SPEED_STAMINUP = 11.8;
const SLIDE_DURATION = 0.68;
const SLIDE_COOLDOWN = 0.85;
const SLIDE_STAMINA_COST = 18;
const SLIDE_CANCEL_SPRINT_MIN_ELAPSED = 0.22;
const SLIDE_CAMERA_ROLL = 0.095;
const SLIDE_FOV_BOOST = 6;

const HEALTH_REGEN_DELAY_BASE = 3.0;
const HEALTH_REGEN_DELAY_QR = 2.1;
const MAX_PITCH = 1.46;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export class PlayerController {
  state: PlayerState;
  pointerLocked = false;

  private readonly canvas: HTMLCanvasElement;
  private difficulty: DifficultyMode = 'classic';
  private settings: GameSettings = {
    sensitivity: 1.0,
    fov: 75,
    masterVolume: 0.7,
    invertY: false,
    showMinimap: true,
    difficulty: 'classic',
  };

  // Input state
  private readonly keysDown = new Set<string>();
  private mouseLeftDown = false;
  private mouseRightDown = false;
  private adsToggled = false;
  private crouchToggled = false;
  private isDragging = false;
  private lastDragX = 0;
  private lastDragY = 0;

  // Queued edge-triggered inputs consumed per update()
  private queuedFirePress = false;
  private queuedReload = false;
  private queuedKnife = false;
  private queuedInteract = false;
  private queuedGrenadePress = false;
  private queuedGrenadeRelease = false;
  private queuedMonkeyBomb = false;
  private queuedCrouchPress = false;
  private queuedSprintPress = false;
  private queuedSwitchSlot: number | null = null;
  private queuedScrollDir = 0;
  private queuedPause = false;
  private queuedToggleMinimap = false;
  private queuedJump = false;

  // Pending mouse look deltas accumulated between frames
  private pendingLookX = 0;
  private pendingLookY = 0;

  // Engine play state tracking
  private wasPlaying = false;

  // Stamina & perk transition helpers
  private sprintExhausted = false;
  private sprintRegenDelay = 0;
  private hadJuggernog = false;
  private hadStaminUp = false;

  // Tactical slide locked direction & roll sign
  private slideDirX = 0;
  private slideDirZ = -1;
  private slideRollSign = 1;

  // Camera feel: eye height, bobbing, recoil spring, roll/flinch, dynamic FOV
  private currentEyeHeight = STANDING_EYE;
  private bobPhase = 0;
  private bobAmount = 0;
  private recoilPitchOffset = 0;
  private recoilYawOffset = 0;
  private strafeRoll = 0;
  private hurtTilt = 0;
  private dynamicFovOffset = 0;

  /** Dynamic move speed multiplier (e.g. 1.3x during Aether Shroud cloak in coop_3ai) */
  public speedMultiplier = 1.0;

  public applyKnockback(fromPos: THREE.Vector3, force: number): void {
    if (force <= 0 || this.state.isDowned) return;
    const dx = this.state.position.x - fromPos.x;
    const dz = this.state.position.z - fromPos.z;
    const len = Math.hypot(dx, dz);
    if (len > 1e-4) {
      this.state.velocity.x += (dx / len) * force;
      this.state.velocity.z += (dz / len) * force;
    }
  }

  // Bound event handlers for clean dispose()
  private readonly onKeyDownBound: (e: KeyboardEvent) => void;
  private readonly onKeyUpBound: (e: KeyboardEvent) => void;
  private readonly onMouseDownBound: (e: MouseEvent) => void;
  private readonly onMouseUpBound: (e: MouseEvent) => void;
  private readonly onMouseMoveBound: (e: MouseEvent) => void;
  private readonly onWheelBound: (e: WheelEvent) => void;
  private readonly onContextMenuBound: (e: MouseEvent) => void;
  private readonly onPointerLockChangeBound: () => void;
  private readonly onBlurBound: () => void;

  constructor(canvas: HTMLCanvasElement, spawn: Vec3, spawnYaw: number) {
    this.canvas = canvas;
    this.state = this.createInitialState(spawn, spawnYaw, 'classic');

    this.onKeyDownBound = this.handleKeyDown.bind(this);
    this.onKeyUpBound = this.handleKeyUp.bind(this);
    this.onMouseDownBound = this.handleMouseDown.bind(this);
    this.onMouseUpBound = this.handleMouseUp.bind(this);
    this.onMouseMoveBound = this.handleMouseMove.bind(this);
    this.onWheelBound = this.handleWheel.bind(this);
    this.onContextMenuBound = (e: MouseEvent) => e.preventDefault();
    this.onPointerLockChangeBound = this.handlePointerLockChange.bind(this);
    this.onBlurBound = this.handleBlur.bind(this);

    if (typeof window !== 'undefined' && typeof document !== 'undefined') {
      window.addEventListener('keydown', this.onKeyDownBound);
      window.addEventListener('keyup', this.onKeyUpBound);
      window.addEventListener('mouseup', this.onMouseUpBound);
      window.addEventListener('blur', this.onBlurBound);
      document.addEventListener('mousemove', this.onMouseMoveBound);
      document.addEventListener('pointerlockchange', this.onPointerLockChangeBound);
      this.canvas.addEventListener('mousedown', this.onMouseDownBound);
      this.canvas.addEventListener('wheel', this.onWheelBound, { passive: false });
      this.canvas.addEventListener('contextmenu', this.onContextMenuBound);
    }
  }

  private createInitialState(
    spawn: Vec3,
    spawnYaw: number,
    difficulty: DifficultyMode
  ): PlayerState {
    const baseMaxHp = difficulty === 'hardcore' ? 80 : 100;
    return {
      position: new THREE.Vector3(spawn.x, spawn.y, spawn.z),
      velocity: new THREE.Vector3(0, 0, 0),
      yaw: spawnYaw,
      pitch: 0,
      hp: baseMaxHp,
      maxHp: baseMaxHp,
      armor: 0,
      maxArmor: 150,
      hitGraceTimer: 0,
      stamina: 100,
      maxStamina: 100,
      points: 500,
      totalPointsEarned: 500,
      isGrounded: true,
      isSprinting: false,
      isCrouching: false,
      isSliding: false,
      slideTimer: 0,
      slideCooldown: 0,
      isAds: false,
      isDowned: false,
      reviveTimer: 0,
      quickReviveUses: 0,
      damageCooldown: 99,
      hurtFlash: 0,
      armorFlash: 0,
      damageDirection: null,
      grenades: 2,
      maxGrenades: 4,
      monkeyBombs: 0,
      maxMonkeyBombs: 2,
      cookingGrenade: false,
      grenadeCookTime: 0,
      perks: new Set<PerkId>(),
      weapons: [createWeaponInstance('m1911', false)],
      activeWeaponIndex: 0,
      currentZone: 'courtyard',
      barrierRepairPointsThisRound: 0,
    };
  }

  reset(spawn: Vec3, spawnYaw: number, difficulty: DifficultyMode): void {
    this.difficulty = difficulty;
    this.state = this.createInitialState(spawn, spawnYaw, difficulty);
    this.currentEyeHeight = STANDING_EYE;
    this.bobPhase = 0;
    this.bobAmount = 0;
    this.recoilPitchOffset = 0;
    this.recoilYawOffset = 0;
    this.strafeRoll = 0;
    this.hurtTilt = 0;
    this.dynamicFovOffset = 0;
    this.slideDirX = -Math.sin(spawnYaw);
    this.slideDirZ = -Math.cos(spawnYaw);
    this.slideRollSign = 1;
    this.sprintExhausted = false;
    this.sprintRegenDelay = 0;
    this.hadJuggernog = false;
    this.hadStaminUp = false;
    this.adsToggled = false;
    this.crouchToggled = false;
    this.clearTransientInputs();
  }

  requestPointerLock(): void {
    this.queuedPause = false;
    if (typeof document === 'undefined' || !this.canvas) return;
    if (document.pointerLockElement === this.canvas) {
      this.pointerLocked = true;
      return;
    }
    try {
      const req = this.canvas.requestPointerLock as unknown as () => Promise<void> | void;
      if (typeof req === 'function') {
        const result = req.call(this.canvas);
        if (result && typeof (result as Promise<void>).catch === 'function') {
          (result as Promise<void>).catch(() => {
            // Pointer lock may be unavailable in sandboxed iframes; fallback controls remain active
          });
        }
      }
    } catch {
      // Fallback drag + arrow keys remain active
    }
  }

  exitPointerLock(): void {
    this.wasPlaying = false;
    this.clearTransientInputs();
    if (typeof document === 'undefined') return;
    if (document.pointerLockElement) {
      try {
        document.exitPointerLock();
      } catch {
        // Ignore if already unlocked
      }
    }
    this.pointerLocked = false;
  }

  setSettings(settings: GameSettings): void {
    this.settings = { ...settings };
    this.difficulty = settings.difficulty;
  }

  private prevAiFire = false;
  private prevAiInteract = false;
  private prevAiKnife = false;
  private prevAiGrenade = false;
  private prevAiSwitch = false;
  private prevAiJump = false;
  private prevAiCrouchSlide = false;
  private prevAiSprint = false;
  private prevAiMonkeyBomb = false;
  private aiInteractPulseTimer = 0;

  update(
    dt: number,
    colliders: AABB[],
    isPlaying: boolean,
    aiOverride?: AIControlOutput
  ): PlayerInputFrame {
    const safeDt = clamp(dt, 0, 0.1);
    this.wasPlaying = isPlaying;

    const wantsPause = this.queuedPause;
    this.queuedPause = false;

    if (!isPlaying) {
      this.pendingLookX = 0;
      this.pendingLookY = 0;
      this.queuedFirePress = false;
      this.queuedReload = false;
      this.queuedKnife = false;
      this.queuedInteract = false;
      this.queuedGrenadePress = false;
      this.queuedGrenadeRelease = false;
      this.queuedMonkeyBomb = false;
      this.queuedCrouchPress = false;
      this.queuedSprintPress = false;
      this.queuedSwitchSlot = null;
      this.queuedScrollDir = 0;
      this.queuedToggleMinimap = false;
      this.queuedJump = false;
      this.mouseLeftDown = false;
      this.mouseRightDown = false;
      this.isDragging = false;
      this.prevAiFire = false;
      this.prevAiInteract = false;
      this.prevAiKnife = false;
      this.prevAiGrenade = false;
      this.prevAiSwitch = false;
      this.prevAiJump = false;
      this.prevAiCrouchSlide = false;
      this.prevAiSprint = false;
      this.prevAiMonkeyBomb = false;
      this.aiInteractPulseTimer = 0;
      return {
        wantsFire: false,
        fireJustPressed: false,
        wantsReload: false,
        wantsKnife: false,
        wantsInteract: false,
        interactHeld: false,
        wantsGrenadeHold: false,
        grenadeReleased: false,
        wantsMonkeyBomb: false,
        slideJustStarted: false,
        switchSlot: null,
        scrollDir: 0,
        wantsPause,
        wantsToggleMinimap: false,
      };
    }

    // 1. Apply Look Input (Neural AI Pilot OR Human Pointer Lock / Drag / Arrow Keys)
    if (aiOverride) {
      this.pendingLookX = 0;
      this.pendingLookY = 0;
      this.state.yaw += aiOverride.turnYawRate * safeDt;
      // Vestibular horizon stabilization matching HeadlessSim.ts & env_cuda.py 1:1
      this.state.pitch = clamp(
        this.state.pitch + (aiOverride.aimPitchRate - this.state.pitch * AI_PITCH_DAMPING) * safeDt,
        -0.85,
        0.65
      );
    } else {
      const sensScale = this.settings.sensitivity * (this.state.isAds ? 0.6 : 1.0);
      const mouseSens = 0.0022 * sensScale;
      const invertSign = this.settings.invertY ? -1 : 1;

      if (this.pendingLookX !== 0 || this.pendingLookY !== 0) {
        this.state.yaw -= this.pendingLookX * mouseSens;
        this.state.pitch = clamp(
          this.state.pitch - this.pendingLookY * mouseSens * invertSign,
          -MAX_PITCH,
          MAX_PITCH
        );
        this.pendingLookX = 0;
        this.pendingLookY = 0;
      }

      // Arrow key look fallback for sandboxed / trackpad play
      const arrowYawSpeed = 2.25 * sensScale;
      const arrowPitchSpeed = 1.55 * sensScale;
      if (this.keysDown.has('ArrowLeft')) this.state.yaw += arrowYawSpeed * safeDt;
      if (this.keysDown.has('ArrowRight')) this.state.yaw -= arrowYawSpeed * safeDt;
      if (this.keysDown.has('ArrowUp')) {
        this.state.pitch = clamp(
          this.state.pitch + arrowPitchSpeed * safeDt * invertSign,
          -MAX_PITCH,
          MAX_PITCH
        );
      }
      if (this.keysDown.has('ArrowDown')) {
        this.state.pitch = clamp(
          this.state.pitch - arrowPitchSpeed * safeDt * invertSign,
          -MAX_PITCH,
          MAX_PITCH
        );
      }
    }

    // 2. Recoil, Hit Grace, Armor Flash & Hurt Recovery
    const recoilDecay = Math.exp(-13.0 * safeDt);
    this.recoilPitchOffset *= recoilDecay;
    this.recoilYawOffset *= recoilDecay;
    if (Math.abs(this.recoilPitchOffset) < 0.0001) this.recoilPitchOffset = 0;
    if (Math.abs(this.recoilYawOffset) < 0.0001) this.recoilYawOffset = 0;

    this.hurtTilt *= Math.exp(-10.0 * safeDt);
    this.state.hitGraceTimer = Math.max(0, this.state.hitGraceTimer - safeDt);
    this.state.armorFlash = Math.max(0, this.state.armorFlash - safeDt * 2.2);
    this.state.slideCooldown = Math.max(0, this.state.slideCooldown - safeDt);

    // 3. Health Regen, Perk Stat Sync & Downed Stance
    const hasJug = this.state.perks.has('juggernog');
    const desiredMaxHp = hasJug
      ? this.difficulty === 'hardcore'
        ? 200
        : 250
      : this.difficulty === 'hardcore'
        ? 80
        : 100;
    if (this.state.maxHp !== desiredMaxHp) {
      this.state.maxHp = desiredMaxHp;
      if (hasJug && !this.hadJuggernog) {
        this.state.hp = desiredMaxHp;
      } else {
        this.state.hp = Math.min(this.state.hp, desiredMaxHp);
      }
    }
    this.hadJuggernog = hasJug;

    this.state.damageCooldown += safeDt;
    this.state.hurtFlash = Math.max(0, this.state.hurtFlash - safeDt * 1.4);
    if (this.state.hurtFlash <= 0.01) {
      this.state.damageDirection = null;
    }

    const regenDelay = this.state.perks.has('quick_revive')
      ? HEALTH_REGEN_DELAY_QR
      : HEALTH_REGEN_DELAY_BASE;

    if (this.state.isDowned) {
      // Note: GameEngine advances reviveTimer and triggers the revival knockback burst at 4.0s
      this.state.isSprinting = false;
      this.state.isAds = false;
      this.state.isCrouching = false;
      this.state.isSliding = false;
      this.state.slideTimer = 0;
      this.adsToggled = false;
      this.crouchToggled = false;
    } else if (
      this.state.hp > 0 &&
      this.state.hp < this.state.maxHp &&
      this.state.damageCooldown >= regenDelay
    ) {
      // Rapid authentic CoD Zombies health regen (~2.1s from critical to full)
      this.state.hp = Math.min(this.state.maxHp, this.state.hp + this.state.maxHp * 0.48 * safeDt);
    }

    // 4. Stance (Tactical Sprint-Slide, Slide-Cancel, ADS, Crouch, Sprint)
    const hasStaminUp = this.state.perks.has('stamin_up');
    const desiredMaxStamina = hasStaminUp ? 200 : 100;
    if (this.state.maxStamina !== desiredMaxStamina) {
      this.state.maxStamina = desiredMaxStamina;
      if (hasStaminUp && !this.hadStaminUp) {
        this.state.stamina = desiredMaxStamina;
      } else {
        this.state.stamina = Math.min(this.state.stamina, desiredMaxStamina);
      }
    }
    this.hadStaminUp = hasStaminUp;

    // Movement input axes
    const moveForward = aiOverride
      ? clamp(aiOverride.moveForward, -1, 1)
      : (this.keysDown.has('KeyW') ? 1 : 0) - (this.keysDown.has('KeyS') ? 1 : 0);
    const moveRight = aiOverride
      ? clamp(aiOverride.moveStrafe, -1, 1)
      : (this.keysDown.has('KeyD') ? 1 : 0) - (this.keysDown.has('KeyA') ? 1 : 0);
    const hasMoveInput = Math.abs(moveForward) > 0.05 || Math.abs(moveRight) > 0.05;

    const shiftHeld = aiOverride
      ? aiOverride.sprint
      : this.keysDown.has('ShiftLeft') || this.keysDown.has('ShiftRight');
    const ctrlHeld = aiOverride
      ? aiOverride.crouchSlide
      : this.keysDown.has('ControlLeft') || this.keysDown.has('ControlRight');

    // Feed full human movement actions (Jump, Crouch/Tactical Sprint-Slide, Slide-Cancel) for AI
    const crouchPress = aiOverride
      ? aiOverride.crouchSlide && !this.prevAiCrouchSlide
      : this.queuedCrouchPress;
    const sprintPress = aiOverride
      ? aiOverride.sprint && !this.prevAiSprint
      : this.queuedSprintPress;
    const jumpPress = aiOverride ? aiOverride.jump && !this.prevAiJump : this.queuedJump;

    const sinY = Math.sin(this.state.yaw);
    const cosY = Math.cos(this.state.yaw);
    const fwdX = -sinY;
    const fwdZ = -cosY;
    const rightX = cosY;
    const rightZ = -sinY;

    let slideJustStarted = false;
    let slideCanceledIntoSprint = false;

    // Check Tactical Sprint-Slide initiation BEFORE normal crouch/sprint transitions (Human & AI identical!)
    if (
      crouchPress &&
      !this.state.isSliding &&
      this.state.isSprinting &&
      this.state.isGrounded &&
      !this.state.isDowned &&
      this.state.slideCooldown <= 0 &&
      this.state.stamina >= SLIDE_STAMINA_COST
    ) {
      const vx = this.state.velocity.x;
      const vz = this.state.velocity.z;
      const vLen = Math.hypot(vx, vz);
      if (vLen > 0.25) {
        this.slideDirX = vx / vLen;
        this.slideDirZ = vz / vLen;
      } else {
        this.slideDirX = fwdX;
        this.slideDirZ = fwdZ;
      }
      this.slideRollSign = moveRight < -0.1 ? -1 : 1;

      this.state.isSliding = true;
      this.state.isCrouching = true;
      this.state.isSprinting = false;
      this.state.isAds = false;
      this.adsToggled = false;
      this.state.slideTimer = SLIDE_DURATION;
      this.state.stamina = Math.max(0, this.state.stamina - SLIDE_STAMINA_COST);
      this.sprintRegenDelay = 0.55;
      if (this.state.stamina <= 0.01) {
        this.sprintExhausted = true;
      }
      slideJustStarted = true;

      const initSpeed = hasStaminUp ? SLIDE_INITIAL_SPEED_STAMINUP : SLIDE_INITIAL_SPEED;
      this.state.velocity.x = this.slideDirX * initSpeed;
      this.state.velocity.z = this.slideDirZ * initSpeed;
    }

    // Active Slide update & Slide-Cancel handling (skip on exact initiation frame)
    if (this.state.isSliding && !slideJustStarted) {
      const slideElapsed = SLIDE_DURATION - this.state.slideTimer;

      // Slide-Cancel #1: Space mid-slide cancels into momentum-preserving jump (only if headroom!)
      if (jumpPress) {
        this.queuedJump = false;
        if (
          this.state.isGrounded &&
          !this.state.isDowned &&
          this.hasHeadroomToStand(colliders)
        ) {
          this.state.isSliding = false;
          this.state.slideTimer = 0;
          this.state.slideCooldown = SLIDE_COOLDOWN;
          this.state.isCrouching = false;
          this.crouchToggled = false;
          this.state.velocity.y = JUMP_VELOCITY;
          this.state.isGrounded = false;
        }
      } else if (
        // Slide-Cancel #2: Pressing Shift again after 0.22s pops smoothly back into sprint if headroom allows
        sprintPress &&
        slideElapsed >= SLIDE_CANCEL_SPRINT_MIN_ELAPSED &&
        !this.state.isDowned &&
        !this.sprintExhausted &&
        this.state.stamina > 0 &&
        this.hasHeadroomToStand(colliders)
      ) {
        this.state.isSliding = false;
        this.state.slideTimer = 0;
        this.state.slideCooldown = SLIDE_COOLDOWN;
        this.state.isCrouching = false;
        this.crouchToggled = false;
        this.state.isSprinting = true;
        slideCanceledIntoSprint = true;
      } else {
        // Advance slide timer
        this.state.slideTimer = Math.max(0, this.state.slideTimer - safeDt);
        if (this.state.slideTimer <= 0 || this.state.isDowned) {
          this.state.isSliding = false;
          this.state.slideTimer = 0;
          this.state.slideCooldown = SLIDE_COOLDOWN;
          if (ctrlHeld || this.crouchToggled || !this.hasHeadroomToStand(colliders)) {
            this.state.isCrouching = true;
          } else {
            this.state.isCrouching = false;
          }
        }
      }
    }

    // ADS state (Right Mouse hold OR Z toggle OR AI ADS)
    const wantsAds =
      !this.state.isDowned && (aiOverride ? aiOverride.ads : this.mouseRightDown || this.adsToggled);

    if (this.state.isSliding) {
      // Remain crouched/non-sprinting while sliding; ADS allowed for tactical slide-hip/cant
      this.state.isCrouching = true;
      this.state.isSprinting = false;
      this.state.isAds = wantsAds;
      if (this.sprintRegenDelay > 0) {
        this.sprintRegenDelay = Math.max(0, this.sprintRegenDelay - safeDt);
      }
    } else {
      // Crouch check (C toggle / Ctrl hold / AI crouchSlide hold); jump or sprint breaks toggle crouch
      const wantsCrouch = !this.state.isDowned && (ctrlHeld || (!aiOverride && this.crouchToggled));
      if (wantsCrouch) {
        this.state.isCrouching = true;
      } else if (this.state.isCrouching) {
        if (this.hasHeadroomToStand(colliders)) {
          this.state.isCrouching = false;
        }
      }

      // Sprint eligibility
      const canSprint =
        !this.state.isDowned &&
        !wantsAds &&
        (shiftHeld || slideCanceledIntoSprint) &&
        (moveForward > 0.2 || slideCanceledIntoSprint) &&
        !this.sprintExhausted &&
        this.state.stamina > 0;

      if (canSprint) {
        if (this.state.isCrouching && this.hasHeadroomToStand(colliders)) {
          this.state.isCrouching = false;
          this.crouchToggled = false;
        }
        this.state.isSprinting = !this.state.isCrouching;
      } else {
        this.state.isSprinting = false;
      }

      if (this.state.isSprinting) {
        this.adsToggled = false;
        this.state.isAds = false;
        const drainRate = 24;
        this.state.stamina = Math.max(0, this.state.stamina - drainRate * safeDt);
        this.sprintRegenDelay = 0.55;
        if (this.state.stamina <= 0.01) {
          this.sprintExhausted = true;
          this.state.isSprinting = false;
        }
      } else {
        this.state.isAds = wantsAds;
        if (this.sprintRegenDelay > 0) {
          this.sprintRegenDelay = Math.max(0, this.sprintRegenDelay - safeDt);
        } else {
          const regenRate = hasStaminUp ? 36 : 26;
          this.state.stamina = Math.min(
            this.state.maxStamina,
            this.state.stamina + regenRate * safeDt
          );
          if (this.sprintExhausted && this.state.stamina >= 20) {
            this.sprintExhausted = false;
          }
        }
      }
    }

    // 5. Compute Target Velocity & Integrate with Sliding AABB Collision
    const activeWeapon = this.state.weapons[this.state.activeWeaponIndex];
    const weaponMoveMult = activeWeapon ? WEAPONS[activeWeapon.id].moveSpeedMult : 1.0;

    if (this.state.isSliding) {
      // Exponential velocity decay from SLIDE_INITIAL_SPEED down to crouch speed (~3.1 m/s)
      const initSpeed = (hasStaminUp ? SLIDE_INITIAL_SPEED_STAMINUP : SLIDE_INITIAL_SPEED) * this.speedMultiplier;
      const endSpeed =
        BASE_WALK_SPEED * CROUCH_SPEED_MULT * weaponMoveMult * (hasStaminUp ? 1.18 : 1.0) * this.speedMultiplier;
      const progress = clamp(1 - this.state.slideTimer / SLIDE_DURATION, 0, 1);
      const decayK = 2.8;
      const expFloor = Math.exp(-decayK);
      const decayRatio = (Math.exp(-decayK * progress) - expFloor) / (1 - expFloor);
      const slideSpeed = endSpeed + (initSpeed - endSpeed) * decayRatio;

      // Locked initial slide direction with ~25% lateral steer
      const perpRightX = -this.slideDirZ;
      const perpRightZ = this.slideDirX;
      const steerX = this.slideDirX + perpRightX * moveRight * 0.25;
      const steerZ = this.slideDirZ + perpRightZ * moveRight * 0.25;
      const steerLen = Math.hypot(steerX, steerZ) || 1;
      this.state.velocity.x = (steerX / steerLen) * slideSpeed;
      this.state.velocity.z = (steerZ / steerLen) * slideSpeed;
    } else {
      let maxSpeed = BASE_WALK_SPEED * weaponMoveMult * this.speedMultiplier;
      if (hasStaminUp) maxSpeed *= 1.18;
      if (this.state.isDowned) {
        maxSpeed = DOWNED_SPEED;
      } else if (this.state.isSprinting) {
        maxSpeed *= SPRINT_SPEED_MULT;
      } else if (this.state.isCrouching) {
        maxSpeed *= CROUCH_SPEED_MULT;
      } else if (this.state.isAds) {
        maxSpeed *= ADS_SPEED_MULT;
      }

      let wishX = fwdX * moveForward + rightX * moveRight;
      let wishZ = fwdZ * moveForward + rightZ * moveRight;
      const wishLen = Math.hypot(wishX, wishZ);
      if (wishLen > 0.0001) {
        wishX = (wishX / wishLen) * maxSpeed;
        wishZ = (wishZ / wishLen) * maxSpeed;
      }

      const response = this.state.isGrounded ? (hasMoveInput ? 18 : 15) : 5.5;
      const blend = 1 - Math.exp(-response * safeDt);
      this.state.velocity.x += (wishX - this.state.velocity.x) * blend;
      this.state.velocity.z += (wishZ - this.state.velocity.z) * blend;

      if (!hasMoveInput && Math.hypot(this.state.velocity.x, this.state.velocity.z) < 0.02) {
        this.state.velocity.x = 0;
        this.state.velocity.z = 0;
      }

      // Jump (Human Space OR AI Jump output)
      if (jumpPress) {
        this.queuedJump = false;
        if (this.state.isGrounded && !this.state.isDowned) {
          if (this.state.isCrouching) {
            if (this.hasHeadroomToStand(colliders)) {
              this.state.isCrouching = false;
              this.crouchToggled = false;
            }
          }
          this.state.velocity.y = JUMP_VELOCITY;
          this.state.isGrounded = false;
        }
      }
    }

    // Gravity
    this.state.velocity.y += GRAVITY * safeDt;

    const playerHeight = this.getPlayerHeight();
    this.moveAndCollide(safeDt, colliders, playerHeight);

    // 6. Smooth Eye Height, View Bobbing, Roll & Dynamic FOV Offset
    const targetEye = this.state.isDowned
      ? DOWNED_EYE
      : this.state.isSliding
        ? SLIDE_EYE
        : this.state.isCrouching
          ? CROUCH_EYE
          : STANDING_EYE;
    this.currentEyeHeight += (targetEye - this.currentEyeHeight) * (1 - Math.exp(-15 * safeDt));

    const horizSpeed = Math.hypot(this.state.velocity.x, this.state.velocity.z);
    if (this.state.isGrounded && horizSpeed > 0.2 && !this.state.isDowned && !this.state.isSliding) {
      const bobFreq = this.state.isSprinting ? 11.5 : 8.2;
      this.bobPhase += safeDt * bobFreq * clamp(horizSpeed / BASE_WALK_SPEED, 0.4, 1.5);
      const targetBob = clamp(horizSpeed / (BASE_WALK_SPEED * SPRINT_SPEED_MULT), 0, 1);
      this.bobAmount += (targetBob - this.bobAmount) * (1 - Math.exp(-10 * safeDt));
    } else {
      this.bobAmount += (0 - this.bobAmount) * (1 - Math.exp(-10 * safeDt));
    }

    const targetRoll = this.state.isDowned
      ? 0.08
      : this.state.isSliding
        ? this.slideRollSign * SLIDE_CAMERA_ROLL
        : -moveRight * (this.state.isAds ? 0.005 : 0.016);
    this.strafeRoll += (targetRoll - this.strafeRoll) * (1 - Math.exp(-12 * safeDt));

    const targetFovOffset =
      this.state.isAds || this.state.isDowned
        ? 0
        : this.state.isSliding
          ? SLIDE_FOV_BOOST
          : this.state.isSprinting
            ? 5
            : 0;
    this.dynamicFovOffset += (targetFovOffset - this.dynamicFovOffset) * (1 - Math.exp(-14 * safeDt));

    // 7. Package PlayerInputFrame & Flush Queued Edge-Triggers
    // Note: GameEngine drives grenadeCookTime, auto-detonation, and grenade count from these inputs.
    let frame: PlayerInputFrame;
    if (aiOverride) {
      const aiFireJust = aiOverride.fire && !this.prevAiFire;
      let aiInteractPulse = false;
      if (aiOverride.interact) {
        if (!this.prevAiInteract) {
          aiInteractPulse = true;
          this.aiInteractPulseTimer = 0.5;
        } else {
          this.aiInteractPulseTimer -= safeDt;
          if (this.aiInteractPulseTimer <= 0) {
            aiInteractPulse = true;
            this.aiInteractPulseTimer = 0.5;
          }
        }
      } else {
        this.aiInteractPulseTimer = 0;
      }
      const aiKnifeJust = aiOverride.knife && !this.prevAiKnife;
      const aiGrenadeStart = aiOverride.grenade && !this.prevAiGrenade;
      const aiGrenadeRelease = !aiOverride.grenade && this.prevAiGrenade;
      const aiSwitchJust = aiOverride.switchWeapon && !this.prevAiSwitch;
      const aiMonkeyJust = aiOverride.monkeyBomb && !this.prevAiMonkeyBomb;

      this.prevAiFire = aiOverride.fire;
      this.prevAiInteract = aiOverride.interact;
      this.prevAiKnife = aiOverride.knife;
      this.prevAiGrenade = aiOverride.grenade;
      this.prevAiSwitch = aiOverride.switchWeapon;
      this.prevAiJump = aiOverride.jump;
      this.prevAiCrouchSlide = aiOverride.crouchSlide;
      this.prevAiSprint = aiOverride.sprint;
      this.prevAiMonkeyBomb = aiOverride.monkeyBomb;

      frame = {
        wantsFire: aiOverride.fire,
        fireJustPressed: aiFireJust || aiOverride.fire,
        wantsReload: aiOverride.reload,
        wantsKnife: aiKnifeJust && !this.state.isDowned,
        wantsInteract: aiInteractPulse && !this.state.isDowned,
        interactHeld: aiOverride.interact && !this.state.isDowned,
        wantsGrenadeHold: aiGrenadeStart && !this.state.isDowned,
        grenadeReleased: aiGrenadeRelease && !this.state.isDowned,
        wantsMonkeyBomb: aiMonkeyJust && !this.state.isDowned,
        slideJustStarted,
        switchSlot: null,
        scrollDir: aiSwitchJust ? 1 : 0,
        wantsPause,
        wantsToggleMinimap: this.queuedToggleMinimap,
      };
    } else {
      this.prevAiFire = false;
      this.prevAiInteract = false;
      this.prevAiKnife = false;
      this.prevAiGrenade = false;
      this.prevAiSwitch = false;
      this.prevAiJump = false;
      this.prevAiCrouchSlide = false;
      this.prevAiSprint = false;
      this.prevAiMonkeyBomb = false;

      const interactHeld = this.keysDown.has('KeyF') || this.keysDown.has('KeyE');
      const wantsGrenadeHold =
        !this.state.isDowned && (this.keysDown.has('KeyG') || this.queuedGrenadePress);
      const grenadeReleased = !this.state.isDowned && this.queuedGrenadeRelease;

      frame = {
        wantsFire: this.mouseLeftDown,
        fireJustPressed: this.queuedFirePress,
        wantsReload: this.queuedReload,
        wantsKnife: this.queuedKnife && !this.state.isDowned,
        wantsInteract: this.queuedInteract && !this.state.isDowned,
        interactHeld: interactHeld && !this.state.isDowned,
        wantsGrenadeHold,
        grenadeReleased,
        wantsMonkeyBomb: this.queuedMonkeyBomb && !this.state.isDowned,
        slideJustStarted,
        switchSlot: this.queuedSwitchSlot,
        scrollDir: this.queuedScrollDir,
        wantsPause,
        wantsToggleMinimap: this.queuedToggleMinimap,
      };
    }

    this.queuedFirePress = false;
    this.queuedReload = false;
    this.queuedKnife = false;
    this.queuedInteract = false;
    this.queuedGrenadePress = false;
    this.queuedGrenadeRelease = false;
    this.queuedMonkeyBomb = false;
    this.queuedCrouchPress = false;
    this.queuedSprintPress = false;
    this.queuedSwitchSlot = null;
    this.queuedScrollDir = 0;
    this.queuedToggleMinimap = false;

    return frame;
  }

  private getPlayerHeight(): number {
    if (this.state.isDowned) return DOWNED_HEIGHT;
    if (this.state.isSliding) return SLIDE_HEIGHT;
    if (this.state.isCrouching) return CROUCH_HEIGHT;
    return STANDING_HEIGHT;
  }

  private hasHeadroomToStand(colliders: AABB[]): boolean {
    const x = this.state.position.x;
    const y = this.state.position.y;
    const z = this.state.position.z;
    if (y + STANDING_HEIGHT > CEILING_Y) return false;
    const r = PLAYER_RADIUS - 0.02;
    const checkMinY = y + SLIDE_HEIGHT * 0.9;
    const checkMaxY = y + STANDING_HEIGHT;
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      if (
        x + r > c.minX &&
        x - r < c.maxX &&
        z + r > c.minZ &&
        z - r < c.maxZ &&
        checkMaxY > c.minY &&
        checkMinY < c.maxY
      ) {
        return false;
      }
    }
    return true;
  }

  private moveAndCollide(dt: number, colliders: AABB[], height: number): void {
    const pos = this.state.position;
    const vel = this.state.velocity;
    const r = PLAYER_RADIUS;
    const eps = 0.001;

    const vMinY = pos.y + 0.08;
    const vMaxY = pos.y + height - 0.04;

    // Separate X-axis resolution (smooth wall sliding)
    const dx = vel.x * dt;
    if (dx !== 0) {
      pos.x += dx;
      for (let i = 0; i < colliders.length; i++) {
        const c = colliders[i];
        if (vMaxY <= c.minY || vMinY >= c.maxY) continue;
        if (pos.z + r <= c.minZ || pos.z - r >= c.maxZ) continue;
        if (pos.x + r > c.minX && pos.x - r < c.maxX) {
          if (dx > 0) {
            pos.x = c.minX - r - eps;
          } else {
            pos.x = c.maxX + r + eps;
          }
          vel.x = 0;
        }
      }
    }

    // Separate Z-axis resolution (smooth wall sliding)
    const dz = vel.z * dt;
    if (dz !== 0) {
      pos.z += dz;
      for (let i = 0; i < colliders.length; i++) {
        const c = colliders[i];
        if (vMaxY <= c.minY || vMinY >= c.maxY) continue;
        if (pos.x + r <= c.minX || pos.x - r >= c.maxX) continue;
        if (pos.z + r > c.minZ && pos.z - r < c.maxZ) {
          if (dz > 0) {
            pos.z = c.minZ - r - eps;
          } else {
            pos.z = c.maxZ + r + eps;
          }
          vel.z = 0;
        }
      }
    }

    // Vertical Y-axis resolution (floor, ceiling, jump landings)
    const prevY = pos.y;
    pos.y += vel.y * dt;
    this.state.isGrounded = false;

    if (pos.y <= 0) {
      pos.y = 0;
      vel.y = 0;
      this.state.isGrounded = true;
    }

    if (pos.y + height > CEILING_Y) {
      pos.y = CEILING_Y - height;
      if (vel.y > 0) vel.y = 0;
    }

    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      if (pos.x + r <= c.minX + 0.01 || pos.x - r >= c.maxX - 0.01) continue;
      if (pos.z + r <= c.minZ + 0.01 || pos.z - r >= c.maxZ - 0.01) continue;

      if (pos.y + height > c.minY && pos.y < c.maxY) {
        if (vel.y <= 0 && prevY >= c.maxY - 0.15) {
          pos.y = c.maxY;
          vel.y = 0;
          this.state.isGrounded = true;
        } else if (vel.y > 0 && prevY + height <= c.minY + 0.15) {
          pos.y = c.minY - height;
          vel.y = 0;
        }
      }
    }

    // Corner depenetration pass so player never snags between adjacent colliders
    const finalMinY = pos.y + 0.08;
    const finalMaxY = pos.y + height - 0.04;
    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < colliders.length; i++) {
        const c = colliders[i];
        if (finalMaxY <= c.minY || finalMinY >= c.maxY) continue;
        const overlapLeft = pos.x + r - c.minX;
        const overlapRight = c.maxX - (pos.x - r);
        const overlapFront = pos.z + r - c.minZ;
        const overlapBack = c.maxZ - (pos.z - r);
        if (overlapLeft > 0 && overlapRight > 0 && overlapFront > 0 && overlapBack > 0) {
          const pushX = overlapLeft < overlapRight ? -overlapLeft : overlapRight;
          const pushZ = overlapFront < overlapBack ? -overlapFront : overlapBack;
          if (Math.abs(pushX) < Math.abs(pushZ)) {
            pos.x += pushX + (pushX < 0 ? -eps : eps);
          } else {
            pos.z += pushZ + (pushZ < 0 ? -eps : eps);
          }
        }
      }
    }
  }

  applyRecoil(pitch: number, yaw: number): void {
    this.recoilPitchOffset = clamp(this.recoilPitchOffset + pitch, -0.15, 0.28);
    this.recoilYawOffset = clamp(this.recoilYawOffset + yaw, -0.14, 0.14);
    // Subtle permanent climb (~18%) so sustained auto fire feels punchy
    this.state.pitch = clamp(this.state.pitch + pitch * 0.18, -MAX_PITCH, MAX_PITCH);
  }

  takeDamage(
    damage: number,
    fromPos?: THREE.Vector3,
    difficultyOrExplosive?: DifficultyMode | boolean,
    isExplosiveArg = false,
    allowSquadDowned = false
  ): {
    applied: boolean;
    hitApplied: boolean;
    downed: boolean;
    dead: boolean;
    gameOver: boolean;
    armorHit: boolean;
    armorBroken: boolean;
    usedQuickRevive?: boolean;
  } {
    let isExplosive = isExplosiveArg;
    if (typeof difficultyOrExplosive === 'string') {
      this.difficulty = difficultyOrExplosive;
    } else if (typeof difficultyOrExplosive === 'boolean') {
      isExplosive = difficultyOrExplosive;
    }

    if (damage <= 0 || this.state.isDowned) {
      return {
        applied: false,
        hitApplied: false,
        downed: false,
        dead: false,
        gameOver: false,
        armorHit: false,
        armorBroken: false,
      };
    }

    // PhD Slider grants complete immunity to explosive damage!
    if (isExplosive && this.state.perks.has('phd_slider')) {
      return {
        applied: false,
        hitApplied: false,
        downed: false,
        dead: false,
        gameOver: false,
        armorHit: false,
        armorBroken: false,
      };
    }

    // Anti-windmill hit grace window prevents unfair same-frame multi-hits
    if (!isExplosive && this.state.hitGraceTimer > 0) {
      return {
        applied: false,
        hitApplied: false,
        downed: false,
        dead: false,
        gameOver: false,
        armorHit: false,
        armorBroken: false,
      };
    }

    if (!isExplosive) {
      this.state.hitGraceTimer = this.difficulty === 'hardcore' ? 0.18 : 0.28;
    }

    // Calculate relative damage direction angle (0 = front, +PI/2 = right, -PI/2 = left, PI = behind)
    if (fromPos) {
      const dx = fromPos.x - this.state.position.x;
      const dz = fromPos.z - this.state.position.z;
      const fx = -Math.sin(this.state.yaw);
      const fz = -Math.cos(this.state.yaw);
      const rx = Math.cos(this.state.yaw);
      const rz = -Math.sin(this.state.yaw);
      const dotFwd = dx * fx + dz * fz;
      const dotRight = dx * rx + dz * rz;
      this.state.damageDirection = Math.atan2(dotRight, dotFwd);
    }

    // Armor Vest absorbs 60% of incoming damage into armor plates
    const prevArmor = this.state.armor;
    let hpDamage = damage;
    let armorHit = false;
    let armorBroken = false;
    if (prevArmor > 0) {
      const absorb = Math.min(prevArmor, damage * 0.6);
      this.state.armor = Math.max(0, prevArmor - absorb);
      hpDamage = Math.max(0, damage - absorb);
      armorHit = absorb > 0;
      armorBroken = this.state.armor <= 0;
      this.state.armorFlash = 1.0;
    }

    this.state.hp = Math.max(0, this.state.hp - hpDamage);
    this.state.damageCooldown = 0;
    this.state.hurtFlash = Math.min(1, this.state.hurtFlash + (armorHit ? 0.52 : 0.78));
    this.hurtTilt = (Math.random() < 0.5 ? -1 : 1) * 0.065;

    if (this.state.hp <= 0) {
      if (this.state.perks.has('quick_revive') && this.state.quickReviveUses < 3) {
        this.state.perks.delete('quick_revive');
        this.state.quickReviveUses += 1;
        this.state.isDowned = true;
        this.state.reviveTimer = 0;
        this.state.isSprinting = false;
        this.state.isSliding = false;
        this.state.slideTimer = 0;
        this.state.isAds = false;
        this.state.cookingGrenade = false;
        this.state.grenadeCookTime = 0;
        this.adsToggled = false;
        return {
          applied: true,
          hitApplied: true,
          downed: true,
          dead: false,
          gameOver: false,
          armorHit,
          armorBroken,
          usedQuickRevive: true,
        };
      }

      this.state.isDowned = true;
      this.state.reviveTimer = 0;
      this.state.isSprinting = false;
      this.state.isSliding = false;
      this.state.slideTimer = 0;
      this.state.isAds = false;
      this.state.cookingGrenade = false;
      this.state.grenadeCookTime = 0;
      this.adsToggled = false;
      if (allowSquadDowned) {
        return {
          applied: true,
          hitApplied: true,
          downed: true,
          dead: false,
          gameOver: false,
          armorHit,
          armorBroken,
          usedQuickRevive: false,
        };
      }
      return {
        applied: true,
        hitApplied: true,
        downed: true,
        dead: true,
        gameOver: true,
        armorHit,
        armorBroken,
        usedQuickRevive: false,
      };
    }

    return {
      applied: true,
      hitApplied: true,
      downed: false,
      dead: false,
      gameOver: false,
      armorHit,
      armorBroken,
    };
  }

  refillArmor(amount = 150): boolean {
    if (amount <= 0 || this.state.armor >= this.state.maxArmor) {
      return false;
    }
    this.state.armor = Math.min(this.state.maxArmor, this.state.armor + amount);
    this.state.armorFlash = 0.6;
    return true;
  }

  completeRevive(): void {
    this.state.isDowned = false;
    this.state.reviveTimer = 0;
    this.state.hp = this.state.maxHp;
    this.state.damageCooldown = 99;
    this.state.hurtFlash = 0;
    this.state.armorFlash = 0;
    this.state.hitGraceTimer = 0;
    this.state.isSliding = false;
    this.state.slideTimer = 0;
    this.state.slideCooldown = 0;
  }

  awardPoints(amount: number, doublePointsActive: boolean): number {
    const gained = Math.round(amount * (doublePointsActive ? 2 : 1));
    this.state.points += gained;
    this.state.totalPointsEarned += gained;
    return gained;
  }

  spendPoints(amount: number): boolean {
    if (this.state.points < amount) return false;
    this.state.points -= amount;
    return true;
  }

  addPerk(perk: PerkId): void {
    this.state.perks.add(perk);
    if (perk === 'juggernog') {
      const jugMaxHp = this.difficulty === 'hardcore' ? 200 : 250;
      this.state.maxHp = jugMaxHp;
      this.state.hp = jugMaxHp;
      this.hadJuggernog = true;
    } else if (perk === 'stamin_up') {
      this.state.maxStamina = 200;
      this.state.stamina = 200;
      this.hadStaminUp = true;
    }
  }

  getDynamicFovOffset(): number {
    return this.dynamicFovOffset;
  }

  getStanceSpreadMultiplier(): number {
    if (this.state.isSliding) return 0.85;
    if (this.state.isCrouching) return 0.65;
    return 1.0;
  }

  getStanceRecoilMultiplier(): number {
    if (this.state.isSliding) return 0.85;
    if (this.state.isCrouching) return 0.7;
    return 1.0;
  }

  getEyePosition(out?: THREE.Vector3): THREE.Vector3 {
    const target = out ?? new THREE.Vector3();
    return target.set(
      this.state.position.x,
      this.state.position.y + this.currentEyeHeight,
      this.state.position.z
    );
  }

  getForwardDirection(out?: THREE.Vector3): THREE.Vector3 {
    const target = out ?? new THREE.Vector3();
    const effectivePitch = clamp(this.state.pitch + this.recoilPitchOffset, -MAX_PITCH, MAX_PITCH);
    const effectiveYaw = this.state.yaw + this.recoilYawOffset;
    const cosP = Math.cos(effectivePitch);
    return target
      .set(-Math.sin(effectiveYaw) * cosP, Math.sin(effectivePitch), -Math.cos(effectiveYaw) * cosP)
      .normalize();
  }

  applyCameraTransform(
    camera: THREE.PerspectiveCamera,
    baseFov: number,
    adsFov: number,
    dt: number
  ): void {
    const safeDt = clamp(dt, 0, 0.1);
    const eye = this.getEyePosition(camera.position);

    // Subtle procedural view bobbing
    const adsDamp = this.state.isAds ? 0.18 : 1.0;
    const bobY = Math.sin(this.bobPhase * 2) * 0.042 * this.bobAmount * adsDamp;
    const bobX = Math.cos(this.bobPhase) * 0.028 * this.bobAmount * adsDamp;
    const rightX = Math.cos(this.state.yaw);
    const rightZ = -Math.sin(this.state.yaw);
    eye.x += rightX * bobX;
    eye.y += bobY;
    eye.z += rightZ * bobX;

    camera.rotation.order = 'YXZ';
    camera.rotation.y = this.state.yaw + this.recoilYawOffset;
    camera.rotation.x = clamp(this.state.pitch + this.recoilPitchOffset, -MAX_PITCH, MAX_PITCH);
    camera.rotation.z = this.strafeRoll + this.hurtTilt;

    // Smooth FOV transition for ADS, Tactical Slide (+6 deg) & Sprint (+5 deg)
    const targetFov = this.state.isAds
      ? adsFov
      : this.state.isSliding
        ? Math.min(115, baseFov + SLIDE_FOV_BOOST)
        : this.state.isSprinting
          ? Math.min(115, baseFov + 5)
          : baseFov;
    const prevFov = camera.fov;
    camera.fov += (targetFov - camera.fov) * (1 - Math.exp(-14 * safeDt));
    if (Math.abs(camera.fov - prevFov) > 0.01) {
      camera.updateProjectionMatrix();
    }
  }

  dispose(): void {
    if (typeof window !== 'undefined' && typeof document !== 'undefined') {
      window.removeEventListener('keydown', this.onKeyDownBound);
      window.removeEventListener('keyup', this.onKeyUpBound);
      window.removeEventListener('mouseup', this.onMouseUpBound);
      window.removeEventListener('blur', this.onBlurBound);
      document.removeEventListener('mousemove', this.onMouseMoveBound);
      document.removeEventListener('pointerlockchange', this.onPointerLockChangeBound);
      this.canvas.removeEventListener('mousedown', this.onMouseDownBound);
      this.canvas.removeEventListener('wheel', this.onWheelBound);
      this.canvas.removeEventListener('contextmenu', this.onContextMenuBound);
    }
  }

  private clearTransientInputs(): void {
    this.keysDown.clear();
    this.mouseLeftDown = false;
    this.mouseRightDown = false;
    this.isDragging = false;
    this.queuedFirePress = false;
    this.queuedReload = false;
    this.queuedKnife = false;
    this.queuedInteract = false;
    this.queuedGrenadePress = false;
    this.queuedGrenadeRelease = false;
    this.queuedMonkeyBomb = false;
    this.queuedCrouchPress = false;
    this.queuedSprintPress = false;
    this.queuedSwitchSlot = null;
    this.queuedScrollDir = 0;
    this.queuedPause = false;
    this.queuedToggleMinimap = false;
    this.queuedJump = false;
    this.pendingLookX = 0;
    this.pendingLookY = 0;
  }

  private handleKeyDown(e: KeyboardEvent): void {
    if (
      e.code === 'Space' ||
      e.code === 'ArrowUp' ||
      e.code === 'ArrowDown' ||
      e.code === 'ArrowLeft' ||
      e.code === 'ArrowRight'
    ) {
      if (this.wasPlaying) e.preventDefault();
    }

    const firstPress = !this.keysDown.has(e.code);
    this.keysDown.add(e.code);

    if (!firstPress) return;

    switch (e.code) {
      case 'Escape':
      case 'KeyP':
        if (this.wasPlaying) {
          this.queuedPause = true;
        }
        break;
      case 'KeyR':
        this.queuedReload = true;
        break;
      case 'KeyV':
        this.queuedKnife = true;
        break;
      case 'KeyF':
      case 'KeyE':
        this.queuedInteract = true;
        break;
      case 'KeyG':
        this.queuedGrenadePress = true;
        break;
      case 'KeyT':
        this.queuedMonkeyBomb = true;
        break;
      case 'KeyZ':
        if (this.wasPlaying) {
          this.adsToggled = !this.adsToggled;
        }
        break;
      case 'KeyC':
        if (this.wasPlaying) {
          this.queuedCrouchPress = true;
          this.crouchToggled = !this.crouchToggled;
        }
        break;
      case 'ControlLeft':
      case 'ControlRight':
        if (this.wasPlaying) {
          this.queuedCrouchPress = true;
        }
        break;
      case 'ShiftLeft':
      case 'ShiftRight':
        if (this.wasPlaying) {
          this.queuedSprintPress = true;
        }
        break;
      case 'Space':
        this.queuedJump = true;
        break;
      case 'Digit1':
        this.queuedSwitchSlot = 0;
        break;
      case 'Digit2':
        this.queuedSwitchSlot = 1;
        break;
      case 'Digit3':
        this.queuedSwitchSlot = 2;
        break;
      case 'KeyM':
        this.queuedToggleMinimap = true;
        break;
      default:
        break;
    }
  }

  private handleKeyUp(e: KeyboardEvent): void {
    this.keysDown.delete(e.code);
    if (e.code === 'KeyG') {
      this.queuedGrenadeRelease = true;
    }
  }

  private handleMouseDown(e: MouseEvent): void {
    if (e.target !== this.canvas) return;
    if (!this.wasPlaying) return;

    if (!this.pointerLocked) {
      this.requestPointerLock();
      this.isDragging = true;
      this.lastDragX = e.clientX;
      this.lastDragY = e.clientY;
    }

    if (e.button === 0) {
      this.mouseLeftDown = true;
      this.queuedFirePress = true;
    } else if (e.button === 1) {
      e.preventDefault();
      this.queuedKnife = true;
    } else if (e.button === 2) {
      this.mouseRightDown = true;
      this.adsToggled = false;
    }
  }

  private handleMouseUp(e: MouseEvent): void {
    if (e.button === 0) {
      this.mouseLeftDown = false;
    } else if (e.button === 2) {
      this.mouseRightDown = false;
    }
    if (!this.mouseLeftDown && !this.mouseRightDown) {
      this.isDragging = false;
    }
  }

  private handleMouseMove(e: MouseEvent): void {
    if (!this.wasPlaying) return;

    if (this.pointerLocked) {
      // Clamp browser spike deltas that occasionally fire right after acquiring pointer lock
      const dx = clamp(e.movementX, -160, 160);
      const dy = clamp(e.movementY, -160, 160);
      this.pendingLookX += dx;
      this.pendingLookY += dy;
    } else if (this.isDragging) {
      const dx = clamp(e.clientX - this.lastDragX, -120, 120);
      const dy = clamp(e.clientY - this.lastDragY, -120, 120);
      this.lastDragX = e.clientX;
      this.lastDragY = e.clientY;
      this.pendingLookX += dx * 1.35;
      this.pendingLookY += dy * 1.35;
    }
  }

  private handleWheel(e: WheelEvent): void {
    if (!this.wasPlaying) return;
    e.preventDefault();
    if (e.deltaY > 0) {
      this.queuedScrollDir = 1;
    } else if (e.deltaY < 0) {
      this.queuedScrollDir = -1;
    }
  }

  private handlePointerLockChange(): void {
    this.pointerLocked =
      typeof document !== 'undefined' && document.pointerLockElement === this.canvas;
  }

  private handleBlur(): void {
    this.keysDown.clear();
    this.mouseLeftDown = false;
    this.mouseRightDown = false;
    this.isDragging = false;
  }
}
