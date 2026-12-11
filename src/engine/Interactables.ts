import * as THREE from 'three';
import type {
  AmmoModId,
  AnnouncementEvent,
  BarrierWindowRuntime,
  DoorRuntime,
  IAudioEngine,
  InteractPrompt,
  MapDefinition,
  MysteryBoxRuntime,
  PackAPunchRuntime,
  PerkId,
  PlayerState,
  WallBuyDef,
  WeaponId,
  WeaponInstance,
  ZoneId,
} from '../types';
import {
  AMMO_MODS,
  AMMO_MOD_COST,
  AMMO_MOD_ORDER,
  MYSTERY_BOX_POOL,
  WEAPONS,
  createWeaponInstance,
  getAmmoCacheCost,
  getPapNextCost,
  getWeaponDisplayName,
  getWeaponMagSize,
  getWeaponMaxReserve,
  getWeaponPapTier,
} from '../config/weapons';
import { PERKS } from '../config/perks';
import { type BuiltMap, syncBarrierPlanks } from './MapBuilder';
import { type LoadedAssets, cloneModelWithUniqueMaterials } from './AssetLoader';
import type { VFXManager } from './VFXManager';

export interface InteractContext {
  player: PlayerState;
  builtMap: BuiltMap;
  mapDef: MapDefinition;
  powerOn: boolean;
  unlockedZones: Set<ZoneId>;
  fireSaleActive: boolean;
  doublePointsActive: boolean;
  audio: IAudioEngine;
  vfx: VFXManager;
  onDoorOpened(door: DoorRuntime): void;
  onPowerActivated(): void;
  onWeaponChanged(): void;
  onPointsPopup(amount: number, label?: string, negative?: boolean): void;
  onAnnounce(ev: AnnouncementEvent): void;
  onStatIncrement(stat: 'doorsOpened' | 'barriersRepaired' | 'mysteryBoxUses' | 'packAPunches'): void;
  onArmorRefill?(): void;
  onMonkeyRefill?(): void;
  onAmmoModApplied?(mod: Exclude<AmmoModId, 'none'>): void;
  onAmmoCacheRefill?(): void;
}

interface CandidateAction {
  score: number;
  prompt: InteractPrompt;
  onPress?: () => void;
  barrier?: BarrierWindowRuntime;
}

const INTERACT_REACH = 2.85;
const DOOR_REACH = 3.15;
const BARRIER_REPAIR_TIME_BASE = 0.85;
const BARRIER_REPAIR_TIME_SPEED_COLA = 0.45;
const BARRIER_REPAIR_POINTS_CAP = 80; // base points cap per round (8 planks = 80 pts, 160 w/ 2X)

const MYSTERY_BOX_COST = 950;
const FIRE_SALE_BOX_COST = 10;
const MYSTERY_BOX_ROLL_DURATION = 3.2;
const MYSTERY_BOX_CLAIM_DURATION = 10.0;
const MYSTERY_BOX_TEDDY_DURATION = 2.6;
const MYSTERY_BOX_RELOCATE_DURATION = 1.4;

const PAP_UPGRADE_DURATION = 3.2;
const PAP_CLAIM_DURATION = 14.0;

const ARMOR_REFILL_COST = 1000;
const MONKEY_BOMB_COST = 1000;

const LEVER_OFF_ANGLE = -0.65;
const LEVER_ON_ANGLE = 0.65;

function getPerkAccent(perk: PerkId): AnnouncementEvent['accent'] {
  switch (perk) {
    case 'quick_revive':
    case 'phd_slider':
      return 'cyan';
    case 'juggernog':
      return 'blood';
    case 'speed_cola':
    case 'mule_kick':
      return 'green';
    case 'double_tap':
    case 'stamin_up':
    case 'deadshot':
    default:
      return 'gold';
  }
}

function getNextAmmoMod(current: AmmoModId): Exclude<AmmoModId, 'none'> {
  if (current === 'none') return AMMO_MOD_ORDER[0];
  const idx = AMMO_MOD_ORDER.indexOf(current);
  if (idx < 0) return AMMO_MOD_ORDER[0];
  return AMMO_MOD_ORDER[(idx + 1) % AMMO_MOD_ORDER.length];
}

function getAmmoModAccent(mod: Exclude<AmmoModId, 'none'>): AnnouncementEvent['accent'] {
  switch (mod) {
    case 'napalm_burst':
      return 'blood';
    case 'shatter_blast':
      return 'gold';
    case 'dead_wire':
    case 'cryofreeze':
    default:
      return 'cyan';
  }
}

function getPapTierRoman(tier: 1 | 2 | 3): 'I' | 'II' | 'III' {
  if (tier === 3) return 'III';
  if (tier === 2) return 'II';
  return 'I';
}

export class InteractablesManager {
  public mysteryBox: MysteryBoxRuntime;
  public packAPunch: PackAPunchRuntime;

  private readonly builtMap: BuiltMap;
  private assets?: LoadedAssets;
  private readonly lidOpenProgress: number[];
  private readonly mountBaseY: number[];
  private readonly papSlotBasePos: THREE.Vector3;

  private rollingPadIndex = 0;
  private rollCycleTimer = 0;
  private rollDisplayWeapon: WeaponId | null = null;
  private willBeTeddy = false;
  private powerLeverProgress = 0;
  private papSparkTimer = 0;
  private animTime = 0;

  // Cached 3D weapon & teddy preview meshes (zero allocations during rolls)
  private readonly weaponMeshCache = new Map<string, THREE.Group>();
  private teddyMesh: THREE.Group | null = null;

  constructor(builtMap: BuiltMap, assets?: LoadedAssets) {
    this.builtMap = builtMap;
    this.assets = assets;
    this.lidOpenProgress = builtMap.mysteryBoxPads.map(() => 0);
    this.mountBaseY = builtMap.mysteryBoxPads.map((pad) => pad.weaponMount.position.y);
    this.papSlotBasePos = builtMap.packAPunch.slotMount.position.clone();

    this.mysteryBox = {
      activePadIndex: 0,
      state: 'idle',
      timer: 0,
      rolledWeaponId: null,
      usesAtCurrentPad: 0,
      fireSaleActive: false,
    };

    this.packAPunch = {
      state: 'idle',
      timer: 0,
      weaponInstance: null,
    };

    this.syncMysteryBoxVisibility(0);
  }

  public setAssets(assets: LoadedAssets): void {
    this.assets = assets;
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
    };
    // Clear cached fallback previews so loaded Blender GLBs are used immediately
    for (const pad of this.builtMap.mysteryBoxPads) {
      this.clearChildren(pad.weaponMount);
    }
    this.clearChildren(this.builtMap.packAPunch.slotMount);
    for (const cached of this.weaponMeshCache.values()) {
      disposeObject(cached);
    }
    this.weaponMeshCache.clear();
    if (this.teddyMesh) {
      disposeObject(this.teddyMesh);
      this.teddyMesh = null;
    }
  }

  public reset(): void {
    this.mysteryBox = {
      activePadIndex: 0,
      state: 'idle',
      timer: 0,
      rolledWeaponId: null,
      usesAtCurrentPad: 0,
      fireSaleActive: false,
    };
    this.packAPunch = {
      state: 'idle',
      timer: 0,
      weaponInstance: null,
    };

    this.rollingPadIndex = 0;
    this.rollCycleTimer = 0;
    this.rollDisplayWeapon = null;
    this.willBeTeddy = false;
    this.powerLeverProgress = 0;
    this.papSparkTimer = 0;
    this.animTime = 0;

    for (let i = 0; i < this.builtMap.mysteryBoxPads.length; i++) {
      this.lidOpenProgress[i] = 0;
      const pad = this.builtMap.mysteryBoxPads[i];
      pad.lid.rotation.x = 0;
      pad.weaponMount.position.y = this.mountBaseY[i];
      pad.weaponMount.rotation.set(0, 0, 0);
      this.clearChildren(pad.weaponMount);
    }

    this.clearChildren(this.builtMap.packAPunch.slotMount);
    this.builtMap.packAPunch.slotMount.position.copy(this.papSlotBasePos);
    this.builtMap.packAPunch.slotMount.rotation.set(0, 0, 0);
    this.builtMap.powerSwitch.lever.rotation.x = LEVER_OFF_ANGLE;

    for (const barrier of this.builtMap.barriers) {
      barrier.repairProgress = 0;
    }

    this.syncMysteryBoxVisibility(0);
  }

  public setFireSale(active: boolean): void {
    this.mysteryBox.fireSaleActive = active;
  }

  public getActiveMysteryBoxPosition(): { x: number; z: number } | null {
    if (this.mysteryBox.state === 'relocating') return null;
    const pad = this.builtMap.mysteryBoxPads[this.mysteryBox.activePadIndex];
    if (!pad) return null;
    return { x: pad.def.x, z: pad.def.z };
  }

  public update(
    dt: number,
    ctx: InteractContext,
    interactPressed: boolean,
    interactHeld: boolean
  ): InteractPrompt | null {
    const step = Math.min(dt, 0.1);
    this.animTime += step;

    // Keep Fire Sale state synchronized with PowerUpManager
    this.mysteryBox.fireSaleActive = ctx.fireSaleActive;

    // 1. Update world machine state machines & visuals every frame
    this.updatePowerSwitchVisual(step, ctx.powerOn);
    this.updateMysteryBox(step, ctx);
    this.updatePackAPunch(step, ctx);

    // Downed players cannot trigger interactables
    if (ctx.player.isDowned) {
      for (const b of ctx.builtMap.barriers) {
        b.repairProgress = 0;
      }
      return null;
    }

    // 2. Gather all valid interactable candidates within reach & prioritize what player faces
    const best = this.findBestCandidate(ctx);

    // 3. Decay repair progress on any barrier NOT actively being repaired
    for (const barrier of ctx.builtMap.barriers) {
      if (!best || best.barrier !== barrier || !interactHeld) {
        if (barrier.repairProgress > 0) {
          barrier.repairProgress = Math.max(0, barrier.repairProgress - step * 3.5);
        }
      }
    }

    if (!best) return null;

    // 4. Execute barrier hold-to-repair OR press-to-interact action
    if (best.barrier) {
      if (interactHeld) {
        this.processBarrierRepair(step, best.barrier, ctx);
        best.prompt.holdProgress = best.barrier.repairProgress;
      }
    } else if (interactPressed && best.onPress) {
      best.onPress();
    }

    return best.prompt;
  }

  // ==========================================================================
  // Candidate Discovery & Facing Priority
  // ==========================================================================

  private findBestCandidate(ctx: InteractContext): CandidateAction | null {
    const { player, builtMap, mapDef } = ctx;
    const px = player.position.x;
    const py = player.position.y + (player.isCrouching ? 1.05 : 1.65);
    const pz = player.position.z;

    const cosP = Math.cos(player.pitch);
    const fwdX = -Math.sin(player.yaw) * cosP;
    const fwdY = Math.sin(player.pitch);
    const fwdZ = -Math.cos(player.yaw) * cosP;

    const candidates: CandidateAction[] = [];

    const scoreTarget = (
      tx: number,
      ty: number,
      tz: number,
      maxDist: number,
      priorityBonus = 0
    ): number | null => {
      const dx = tx - px;
      const dz = tz - pz;
      const horizDist = Math.hypot(dx, dz);
      if (horizDist > maxDist) return null;

      const dy = ty - py;
      const dist3D = Math.hypot(dx, dy, dz);
      if (dist3D < 0.001) return -2 + priorityBonus;

      const dot = (dx * fwdX + dy * fwdY + dz * fwdZ) / dist3D;
      // Require roughly looking toward the object unless standing right next to it
      if (horizDist > 1.35 && dot < 0.1) return null;

      return horizDist - dot * 1.45 - priorityBonus;
    };

    // 1. Boardable Barriers (same zone, damaged planks)
    for (const barrier of builtMap.barriers) {
      if (barrier.planks >= barrier.maxPlanks) continue;
      if (barrier.def.zone !== player.currentZone) continue;

      const score = scoreTarget(barrier.def.x, 1.35, barrier.def.z, INTERACT_REACH + 0.15);
      if (score === null) continue;

      const earnsPoints = player.barrierRepairPointsThisRound < BARRIER_REPAIR_POINTS_CAP;
      const ptsValue = ctx.doublePointsActive ? 20 : 10;
      candidates.push({
        score,
        barrier,
        prompt: {
          id: `barrier_${barrier.def.id}`,
          label: 'Rebuild Barrier',
          sublabel: earnsPoints
            ? `Hold [F] — +${ptsValue} PTS (${barrier.planks}/${barrier.maxPlanks})`
            : `Hold [F] (${barrier.planks}/${barrier.maxPlanks})`,
          canAfford: true,
          requiresHold: true,
          holdProgress: barrier.repairProgress,
          kind: 'barrier',
        },
      });
    }

    // 2. Buyable Doors (can open from either side)
    for (const door of builtMap.doors) {
      if (door.isOpen) continue;
      const score = scoreTarget(door.def.x, 1.6, door.def.z, DOOR_REACH);
      if (score === null) continue;

      const cost = door.def.cost;
      const canAfford = player.points >= cost;
      candidates.push({
        score,
        prompt: {
          id: `door_${door.def.id}`,
          label: `Open ${door.def.name}`,
          sublabel: canAfford ? 'Press [F] to Clear Debris' : 'Insufficient Points',
          cost,
          canAfford,
          kind: 'door',
        },
        onPress: () => this.tryOpenDoor(door, ctx),
      });
    }

    // 3. Wall-Buys (same zone)
    for (const wb of mapDef.wallBuys) {
      if (wb.zone !== player.currentZone) continue;
      const score = scoreTarget(wb.x, wb.y, wb.z, INTERACT_REACH);
      if (score === null) continue;

      const owned = player.weapons.find((w) => w.id === wb.weaponId);
      const spec = WEAPONS[wb.weaponId];

      if (!owned) {
        const canAfford = player.points >= wb.cost;
        candidates.push({
          score,
          prompt: {
            id: `wallbuy_${wb.id}`,
            label: `Buy ${spec.name}`,
            sublabel: canAfford ? 'Press [F]' : 'Insufficient Points',
            cost: wb.cost,
            canAfford,
            kind: 'wallbuy',
          },
          onPress: () => this.tryWallBuy(wb, ctx),
        });
      } else {
        const effectiveOwned =
          owned.upgraded && owned.papTier === 0 ? { ...owned, papTier: 1 as const } : owned;
        const maxReserve = getWeaponMaxReserve(effectiveOwned);
        const maxMag = getWeaponMagSize(effectiveOwned);
        const isFull = owned.reserveAmmo >= maxReserve && owned.ammoInMag >= maxMag;
        const isUpgraded = getWeaponPapTier(effectiveOwned) > 0 || owned.upgraded;
        const ammoCost = isUpgraded ? 4500 : Math.floor(wb.cost / 2);
        const displayName = getWeaponDisplayName(effectiveOwned);

        candidates.push({
          score,
          prompt: {
            id: `wallbuy_${wb.id}`,
            label: isFull ? `${displayName} Ammo Full` : `Buy ${displayName} Ammo`,
            sublabel: isFull
              ? 'Maximum Ammunition'
              : isUpgraded
                ? 'Pack-a-Punch Ammo'
                : 'Press [F]',
            cost: isFull ? undefined : ammoCost,
            canAfford: !isFull && player.points >= ammoCost,
            kind: 'wallbuy',
          },
          onPress: () => this.tryWallBuy(wb, ctx),
        });
      }
    }

    // 4. Perk-a-Cola Machines (same zone)
    for (const pm of mapDef.perkMachines) {
      if (pm.zone !== player.currentZone) continue;
      const score = scoreTarget(pm.x, 1.35, pm.z, INTERACT_REACH);
      if (score === null) continue;

      const perk = PERKS[pm.id];
      const alreadyOwned = player.perks.has(pm.id);
      const maxUses = perk.maxUsesSolo ?? 3;
      const outOfStock = pm.id === 'quick_revive' && player.quickReviveUses >= maxUses;
      const needsPower = perk.requiresPower && !ctx.powerOn;

      if (alreadyOwned) {
        candidates.push({
          score,
          prompt: {
            id: `perk_${pm.id}`,
            label: `${perk.name}`,
            sublabel: 'Already Owned',
            canAfford: false,
            kind: 'perk',
          },
          onPress: () => ctx.audio.playDenied(),
        });
      } else if (needsPower) {
        candidates.push({
          score,
          prompt: {
            id: `perk_${pm.id}`,
            label: `${perk.name}`,
            sublabel: 'Requires Power — Activate Switch in Generator Hall',
            canAfford: false,
            kind: 'perk',
          },
          onPress: () => ctx.audio.playDenied(),
        });
      } else if (outOfStock) {
        candidates.push({
          score,
          prompt: {
            id: `perk_${pm.id}`,
            label: `${perk.name}`,
            sublabel: 'Machine Empty (Max 3 Solo Uses)',
            canAfford: false,
            kind: 'perk',
          },
          onPress: () => ctx.audio.playDenied(),
        });
      } else {
        const canAfford = player.points >= perk.cost;
        candidates.push({
          score,
          prompt: {
            id: `perk_${pm.id}`,
            label: `Buy ${perk.name}`,
            sublabel: perk.description,
            cost: perk.cost,
            canAfford,
            kind: 'perk',
          },
          onPress: () => this.tryBuyPerk(pm.id, ctx),
        });
      }
    }

    // 5. Power Switch (same zone, while power is off)
    if (!ctx.powerOn && mapDef.powerSwitch.zone === player.currentZone) {
      const ps = mapDef.powerSwitch;
      const score = scoreTarget(ps.x, ps.y, ps.z, INTERACT_REACH, 0.25);
      if (score !== null) {
        candidates.push({
          score,
          prompt: {
            id: 'power_switch',
            label: 'Activate Power',
            sublabel: 'Press [F] — Brings Perks & Pack-a-Punch Online',
            canAfford: true,
            kind: 'power',
          },
          onPress: () => this.activatePower(ctx),
        });
      }
    }

    // 6. Mystery Box (active pad, or ALL pads during Fire Sale!)
    for (let i = 0; i < builtMap.mysteryBoxPads.length; i++) {
      const pad = builtMap.mysteryBoxPads[i];
      if (pad.def.zone !== player.currentZone) continue;
      if (!pad.boxGroup.visible) continue;

      const isActiveRollPad = i === this.rollingPadIndex;
      const priority =
        this.mysteryBox.state === 'ready' && isActiveRollPad ? 0.35 : 0.1;
      const score = scoreTarget(pad.def.x, 1.0, pad.def.z, INTERACT_REACH + 0.2, priority);
      if (score === null) continue;

      if (this.mysteryBox.state === 'idle') {
        const cost = this.mysteryBox.fireSaleActive ? FIRE_SALE_BOX_COST : MYSTERY_BOX_COST;
        const canAfford = player.points >= cost;
        candidates.push({
          score,
          prompt: {
            id: `mysterybox_${pad.def.id}`,
            label: 'Mystery Box',
            sublabel: this.mysteryBox.fireSaleActive
              ? 'FIRE SALE! Press [F] for Random Weapon'
              : 'Press [F] for Random Weapon',
            cost,
            canAfford,
            kind: 'mysterybox',
          },
          onPress: () => this.tryRollMysteryBox(i, ctx),
        });
      } else if (
        this.mysteryBox.state === 'ready' &&
        isActiveRollPad &&
        this.mysteryBox.rolledWeaponId
      ) {
        const spec = WEAPONS[this.mysteryBox.rolledWeaponId];
        candidates.push({
          score,
          prompt: {
            id: `mysterybox_claim_${pad.def.id}`,
            label: `Take ${spec.name}`,
            sublabel: `Press [F] to Equip (${Math.ceil(this.mysteryBox.timer)}s)`,
            canAfford: true,
            kind: 'mysterybox',
          },
          onPress: () => this.claimMysteryBoxWeapon(ctx),
        });
      } else if (this.mysteryBox.state === 'rolling' && isActiveRollPad) {
        candidates.push({
          score,
          prompt: {
            id: `mysterybox_rolling_${pad.def.id}`,
            label: 'Mystery Box Rolling...',
            sublabel: 'Stand by for weapon drop',
            canAfford: false,
            kind: 'mysterybox',
          },
        });
      } else if (this.mysteryBox.state === 'teddy' && isActiveRollPad) {
        candidates.push({
          score,
          prompt: {
            id: `mysterybox_teddy_${pad.def.id}`,
            label: 'BYE BYE!',
            sublabel: 'Mystery Box Relocating...',
            canAfford: false,
            kind: 'mysterybox',
          },
        });
      }
    }

    // 7. Pack-a-Punch Machine — 3-Tier Upgrade (5,000 -> 12,000 -> 25,000) + Tier III Ammo Mods
    if (mapDef.packAPunch.zone === player.currentZone) {
      const pap = mapDef.packAPunch;
      const priority = this.packAPunch.state === 'ready' ? 0.4 : 0.1;
      const score = scoreTarget(pap.x, 1.3, pap.z, INTERACT_REACH + 0.25, priority);
      if (score !== null) {
        if (!ctx.powerOn) {
          candidates.push({
            score,
            prompt: {
              id: 'pack_a_punch',
              label: 'Pack-a-Punch',
              sublabel: 'Requires Power — Activate Switch in Generator Hall',
              canAfford: false,
              kind: 'pap',
            },
            onPress: () => ctx.audio.playDenied(),
          });
        } else if (this.packAPunch.state === 'upgrading') {
          candidates.push({
            score,
            prompt: {
              id: 'pack_a_punch_busy',
              label: 'Pack-a-Punch Upgrading...',
              sublabel: `Ready in ${Math.max(0.1, this.packAPunch.timer).toFixed(1)}s`,
              canAfford: false,
              kind: 'pap',
            },
          });
        } else if (this.packAPunch.state === 'ready' && this.packAPunch.weaponInstance) {
          const papName = getWeaponDisplayName(this.packAPunch.weaponInstance);
          candidates.push({
            score,
            prompt: {
              id: 'pack_a_punch_claim',
              label: `Take ${papName}`,
              sublabel: `Press [F] to Claim (${Math.ceil(this.packAPunch.timer)}s)`,
              canAfford: true,
              kind: 'pap',
            },
            onPress: () => this.claimPackAPunchWeapon(ctx),
          });
        } else {
          const activeWeapon = player.weapons[player.activeWeaponIndex];
          if (!activeWeapon) {
            candidates.push({
              score,
              prompt: {
                id: 'pack_a_punch',
                label: 'Pack-a-Punch',
                sublabel: 'No Weapon Equipped',
                canAfford: false,
                kind: 'pap',
              },
              onPress: () => ctx.audio.playDenied(),
            });
          } else {
            const tier = getWeaponPapTier(activeWeapon);
            const nextCost = getPapNextCost(activeWeapon);
            if (nextCost !== null) {
              const nextTier = (tier + 1) as 1 | 2 | 3;
              const tierRoman = getPapTierRoman(nextTier);
              const spec = WEAPONS[activeWeapon.id];
              const targetName =
                nextTier === 1 ? spec.papName : `${spec.papName} ${tierRoman}`;
              const canAfford = player.points >= nextCost;
              candidates.push({
                score,
                prompt: {
                  id: 'pack_a_punch',
                  label:
                    nextTier === 1
                      ? `Pack-a-Punch ${spec.name}`
                      : `Pack-a-Punch Tier ${tierRoman}`,
                  sublabel: canAfford ? `Upgrade to ${targetName}` : 'Insufficient Points',
                  cost: nextCost,
                  canAfford,
                  kind: 'pap',
                },
                onPress: () => this.tryStartPackAPunch(ctx),
              });
            } else {
              // Max Tier III weapon: allow cycling Elemental Ammo Mods for 2,000 pts!
              const nextModId = getNextAmmoMod(activeWeapon.ammoMod);
              const nextMod = AMMO_MODS[nextModId];
              const canAfford = player.points >= AMMO_MOD_COST;
              candidates.push({
                score,
                prompt: {
                  id: 'pack_a_punch_mod',
                  label: `Equip ${nextMod.name} Ammo Mod`,
                  sublabel: canAfford ? nextMod.description : 'Insufficient Points',
                  cost: AMMO_MOD_COST,
                  canAfford,
                  kind: 'pap',
                },
                onPress: () => this.tryApplyAmmoMod(ctx, 'pap'),
              });
            }
          }
        }
      }
    }

    // 8. Armor & Tactical Bench (Smart Priority: Armor Plates -> Monkey Bombs -> Ammo Mod)
    for (const bench of mapDef.armorBenches ?? []) {
      if (bench.zone !== player.currentZone) continue;
      const score = scoreTarget(bench.x, 1.15, bench.z, INTERACT_REACH);
      if (score === null) continue;

      if (player.armor < player.maxArmor) {
        const canAfford = player.points >= ARMOR_REFILL_COST;
        candidates.push({
          score,
          prompt: {
            id: `armor_bench_${bench.id}`,
            label: 'Refill Armor Plates',
            sublabel: canAfford
              ? `Restore Ballistic Armor (${Math.round(player.armor)}/${player.maxArmor})`
              : 'Insufficient Points',
            cost: ARMOR_REFILL_COST,
            canAfford,
            kind: 'armor_bench',
          },
          onPress: () => this.tryRefillArmor(ctx),
        });
      } else if (player.monkeyBombs < player.maxMonkeyBombs) {
        const canAfford = player.points >= MONKEY_BOMB_COST;
        candidates.push({
          score,
          prompt: {
            id: `armor_bench_${bench.id}`,
            label: 'Buy Monkey Bombs',
            sublabel: canAfford
              ? `Refill Tactical Decoys (${player.monkeyBombs}/${player.maxMonkeyBombs})`
              : 'Insufficient Points',
            cost: MONKEY_BOMB_COST,
            canAfford,
            kind: 'armor_bench',
          },
          onPress: () => this.tryBuyMonkeyBombs(ctx),
        });
      } else {
        const activeWeapon = player.weapons[player.activeWeaponIndex];
        if (!activeWeapon) {
          candidates.push({
            score,
            prompt: {
              id: `armor_bench_${bench.id}`,
              label: 'Armor Bench',
              sublabel: 'Equip a weapon to install Ammo Mods',
              canAfford: false,
              kind: 'armor_bench',
            },
            onPress: () => ctx.audio.playDenied(),
          });
        } else {
          const nextModId = getNextAmmoMod(activeWeapon.ammoMod);
          const nextMod = AMMO_MODS[nextModId];
          const canAfford = player.points >= AMMO_MOD_COST;
          candidates.push({
            score,
            prompt: {
              id: `armor_bench_${bench.id}`,
              label: `Equip ${nextMod.name} Ammo Mod`,
              sublabel: canAfford ? nextMod.description : 'Insufficient Points',
              cost: AMMO_MOD_COST,
              canAfford,
              kind: 'armor_bench',
            },
            onPress: () => this.tryApplyAmmoMod(ctx, 'armor_bench'),
          });
        }
      }
    }

    // 9. Ammo Cache Crates (Refill any equipped weapon's ammo)
    for (const cache of mapDef.ammoCaches ?? []) {
      if (cache.zone !== player.currentZone) continue;
      const score = scoreTarget(cache.x, 0.85, cache.z, INTERACT_REACH);
      if (score === null) continue;

      const activeWeapon = player.weapons[player.activeWeaponIndex];
      if (!activeWeapon) {
        candidates.push({
          score,
          prompt: {
            id: `ammo_cache_${cache.id}`,
            label: 'Ammo Cache',
            sublabel: 'No Weapon Equipped',
            canAfford: false,
            kind: 'ammo_cache',
          },
          onPress: () => ctx.audio.playDenied(),
        });
        continue;
      }

      const maxMag = getWeaponMagSize(activeWeapon);
      const maxReserve = getWeaponMaxReserve(activeWeapon);
      const isFull = activeWeapon.ammoInMag >= maxMag && activeWeapon.reserveAmmo >= maxReserve;
      const displayName = getWeaponDisplayName(activeWeapon);

      if (!isFull) {
        const cost = getAmmoCacheCost(activeWeapon);
        const canAfford = player.points >= cost;
        candidates.push({
          score,
          prompt: {
            id: `ammo_cache_${cache.id}`,
            label: `Refill ${displayName} Ammo`,
            sublabel: canAfford ? 'Fill Magazine & Reserve' : 'Insufficient Points',
            cost,
            canAfford,
            kind: 'ammo_cache',
          },
          onPress: () => this.tryAmmoCacheRefill(ctx),
        });
      } else {
        candidates.push({
          score,
          prompt: {
            id: `ammo_cache_${cache.id}`,
            label: `${displayName} Ammo Full`,
            sublabel: 'Maximum Ammunition',
            canAfford: false,
            kind: 'ammo_cache',
          },
          onPress: () => ctx.audio.playDenied(),
        });
      }
    }

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => a.score - b.score);
    return candidates[0];
  }

  // ==========================================================================
  // Interactable Actions
  // ==========================================================================

  private spendPoints(ctx: InteractContext, cost: number, label?: string): boolean {
    if (ctx.player.points < cost) {
      ctx.audio.playDenied();
      return false;
    }
    ctx.player.points -= cost;
    if (cost > 0) {
      ctx.onPointsPopup(cost, label, true);
    }
    return true;
  }

  private awardPoints(ctx: InteractContext, baseAmount: number, label?: string): number {
    const gained = ctx.doublePointsActive ? baseAmount * 2 : baseAmount;
    ctx.player.points += gained;
    ctx.player.totalPointsEarned += gained;
    ctx.onPointsPopup(gained, label, false);
    return gained;
  }

  private giveWeaponToPlayer(ctx: InteractContext, weapon: WeaponInstance): void {
    const player = ctx.player;
    const maxWeapons = player.perks.has('mule_kick') ? 3 : 2;
    if (player.weapons.length < maxWeapons) {
      player.weapons.push(weapon);
      player.activeWeaponIndex = player.weapons.length - 1;
    } else {
      player.weapons[player.activeWeaponIndex] = weapon;
    }
    ctx.onWeaponChanged();
  }

  private processBarrierRepair(
    dt: number,
    barrier: BarrierWindowRuntime,
    ctx: InteractContext
  ): void {
    if (barrier.planks >= barrier.maxPlanks) {
      barrier.repairProgress = 0;
      return;
    }

    const repairDuration = ctx.player.perks.has('speed_cola')
      ? BARRIER_REPAIR_TIME_SPEED_COLA
      : BARRIER_REPAIR_TIME_BASE;
    barrier.repairProgress += dt / repairDuration;

    if (barrier.repairProgress >= 1.0) {
      barrier.repairProgress = 0;
      barrier.planks = Math.min(barrier.maxPlanks, barrier.planks + 1);
      syncBarrierPlanks(barrier);
      ctx.audio.playBarrierRepair();
      ctx.vfx.spawnWoodSplinters(new THREE.Vector3(barrier.def.x, 1.4, barrier.def.z));
      ctx.onStatIncrement('barriersRepaired');

      if (ctx.player.barrierRepairPointsThisRound < BARRIER_REPAIR_POINTS_CAP) {
        ctx.player.barrierRepairPointsThisRound += 10;
        this.awardPoints(ctx, 10, 'REPAIR');
      }
    }
  }

  private tryOpenDoor(door: DoorRuntime, ctx: InteractContext): void {
    if (door.isOpen) return;
    if (!this.spendPoints(ctx, door.def.cost, door.def.name.toUpperCase())) return;

    door.isOpen = true;
    ctx.audio.playDoorOpen();
    ctx.onDoorOpened(door);
    ctx.onStatIncrement('doorsOpened');
  }

  private tryWallBuy(wb: WallBuyDef, ctx: InteractContext): void {
    const owned = ctx.player.weapons.find((w) => w.id === wb.weaponId);
    const spec = WEAPONS[wb.weaponId];

    if (!owned) {
      if (!this.spendPoints(ctx, wb.cost, spec.name.toUpperCase())) return;
      const inst = createWeaponInstance(wb.weaponId, false);
      this.giveWeaponToPlayer(ctx, inst);
      ctx.audio.playPurchase();
    } else {
      if (owned.upgraded && owned.papTier === 0) {
        owned.papTier = 1;
      }
      const maxReserve = getWeaponMaxReserve(owned);
      const maxMag = getWeaponMagSize(owned);
      if (owned.reserveAmmo >= maxReserve && owned.ammoInMag >= maxMag) {
        ctx.audio.playDenied();
        return;
      }
      const isUpgraded = getWeaponPapTier(owned) > 0 || owned.upgraded;
      const ammoCost = isUpgraded ? 4500 : Math.floor(wb.cost / 2);
      if (!this.spendPoints(ctx, ammoCost, 'AMMO')) return;
      owned.reserveAmmo = maxReserve;
      owned.ammoInMag = maxMag;
      ctx.audio.playPurchase();
    }
  }

  private tryRefillArmor(ctx: InteractContext): void {
    const player = ctx.player;
    if (player.armor >= player.maxArmor) {
      ctx.audio.playDenied();
      return;
    }
    if (!this.spendPoints(ctx, ARMOR_REFILL_COST, 'ARMOR PLATES')) return;

    player.armor = player.maxArmor;
    player.armorFlash = 0.55;
    ctx.audio.playPurchase();
    ctx.onArmorRefill?.();
    ctx.onAnnounce({
      title: 'ARMOR PLATES REFILLED',
      subtitle: `Ballistic Armor ${player.maxArmor}/${player.maxArmor}`,
      accent: 'cyan',
      duration: 2.2,
    });
  }

  private tryBuyMonkeyBombs(ctx: InteractContext): void {
    const player = ctx.player;
    if (player.monkeyBombs >= player.maxMonkeyBombs) {
      ctx.audio.playDenied();
      return;
    }
    if (!this.spendPoints(ctx, MONKEY_BOMB_COST, 'MONKEY BOMBS')) return;

    player.monkeyBombs = player.maxMonkeyBombs;
    ctx.audio.playPurchase();
    ctx.onMonkeyRefill?.();
    ctx.onAnnounce({
      title: 'MONKEY BOMBS EQUIPPED',
      subtitle: `Tactical Decoys Ready (${player.monkeyBombs}/${player.maxMonkeyBombs})`,
      accent: 'gold',
      duration: 2.4,
    });
  }

  private tryApplyAmmoMod(ctx: InteractContext, source: 'pap' | 'armor_bench'): void {
    const player = ctx.player;
    const activeWeapon = player.weapons[player.activeWeaponIndex];
    if (!activeWeapon) {
      ctx.audio.playDenied();
      return;
    }
    if (source === 'pap' && (!ctx.powerOn || getWeaponPapTier(activeWeapon) < 3)) {
      ctx.audio.playDenied();
      return;
    }

    const nextModId = getNextAmmoMod(activeWeapon.ammoMod);
    const nextMod = AMMO_MODS[nextModId];
    if (!this.spendPoints(ctx, AMMO_MOD_COST, nextMod.name.toUpperCase())) return;

    activeWeapon.ammoMod = nextModId;
    ctx.audio.playAmmoMod(nextModId);
    ctx.audio.playPurchase();
    if (source === 'pap') {
      const sparkPos = new THREE.Vector3();
      this.builtMap.packAPunch.slotMount.getWorldPosition(sparkPos);
      ctx.vfx.spawnSparks(sparkPos, 10);
    }
    ctx.onAmmoModApplied?.(nextModId);
    ctx.onAnnounce({
      title: `${nextMod.name.toUpperCase()} EQUIPPED`,
      subtitle: `${getWeaponDisplayName(activeWeapon)} — ${nextMod.description}`,
      accent: getAmmoModAccent(nextModId),
      duration: 2.8,
    });
  }

  private tryAmmoCacheRefill(ctx: InteractContext): void {
    const player = ctx.player;
    const activeWeapon = player.weapons[player.activeWeaponIndex];
    if (!activeWeapon) {
      ctx.audio.playDenied();
      return;
    }

    const maxMag = getWeaponMagSize(activeWeapon);
    const maxReserve = getWeaponMaxReserve(activeWeapon);
    if (activeWeapon.ammoInMag >= maxMag && activeWeapon.reserveAmmo >= maxReserve) {
      ctx.audio.playDenied();
      return;
    }

    const cost = getAmmoCacheCost(activeWeapon);
    if (!this.spendPoints(ctx, cost, 'AMMO CACHE')) return;

    activeWeapon.ammoInMag = maxMag;
    activeWeapon.reserveAmmo = maxReserve;
    ctx.audio.playPurchase();
    ctx.onAmmoCacheRefill?.();
  }

  private tryBuyPerk(perkId: PerkId, ctx: InteractContext): void {
    const perk = PERKS[perkId];
    if (ctx.player.perks.has(perkId)) {
      ctx.audio.playDenied();
      return;
    }
    if (perk.requiresPower && !ctx.powerOn) {
      ctx.audio.playDenied();
      return;
    }
    if (perkId === 'quick_revive' && ctx.player.quickReviveUses >= (perk.maxUsesSolo ?? 3)) {
      ctx.audio.playDenied();
      return;
    }
    if (!this.spendPoints(ctx, perk.cost, perk.name.toUpperCase())) return;

    ctx.player.perks.add(perkId);
    if (perkId === 'juggernog') {
      const juggMax = ctx.player.maxHp <= 80 ? 200 : 250;
      ctx.player.maxHp = juggMax;
      ctx.player.hp = Math.min(juggMax, ctx.player.hp + (juggMax - 100));
    } else if (perkId === 'stamin_up') {
      ctx.player.maxStamina = 200;
      ctx.player.stamina = 200;
    }

    ctx.audio.playPerkJingle(perkId);
    ctx.onAnnounce({
      title: perk.name.toUpperCase(),
      subtitle: perk.description,
      accent: getPerkAccent(perkId),
      duration: 2.8,
    });
  }

  private activatePower(ctx: InteractContext): void {
    if (ctx.powerOn) return;
    ctx.audio.playPowerOn();
    ctx.onPowerActivated();
    ctx.onAnnounce({
      title: 'POWER ACTIVATED',
      subtitle: 'Perks & Pack-a-Punch Online!',
      accent: 'cyan',
      duration: 3.6,
    });
  }

  private updatePowerSwitchVisual(dt: number, powerOn: boolean): void {
    const target = powerOn ? 1 : 0;
    this.powerLeverProgress += (target - this.powerLeverProgress) * Math.min(1, dt * 8.0);
    this.builtMap.powerSwitch.lever.rotation.x =
      LEVER_OFF_ANGLE + (LEVER_ON_ANGLE - LEVER_OFF_ANGLE) * this.powerLeverProgress;
  }

  // ==========================================================================
  // Mystery Box State Machine & Visuals
  // ==========================================================================

  private tryRollMysteryBox(padIndex: number, ctx: InteractContext): void {
    if (this.mysteryBox.state !== 'idle') return;
    const isFireSale = this.mysteryBox.fireSaleActive || ctx.fireSaleActive;
    const cost = isFireSale ? FIRE_SALE_BOX_COST : MYSTERY_BOX_COST;
    if (!this.spendPoints(ctx, cost, 'MYSTERY BOX')) return;

    this.rollingPadIndex = padIndex;
    this.mysteryBox.state = 'rolling';
    this.mysteryBox.timer = MYSTERY_BOX_ROLL_DURATION;
    this.mysteryBox.rolledWeaponId = null;
    this.rollCycleTimer = 0;
    this.rollDisplayWeapon = null;

    // Teddy Bear check: after 4+ uses at current pad (not during Fire Sale)
    const canRelocate =
      !isFireSale &&
      padIndex === this.mysteryBox.activePadIndex &&
      this.builtMap.mysteryBoxPads.length > 1;
    this.willBeTeddy = canRelocate && this.shouldTriggerTeddy(this.mysteryBox.usesAtCurrentPad);

    if (!this.willBeTeddy) {
      this.mysteryBox.rolledWeaponId = this.pickRandomBoxWeapon(ctx.player);
      if (!isFireSale && padIndex === this.mysteryBox.activePadIndex) {
        this.mysteryBox.usesAtCurrentPad += 1;
      }
    }

    ctx.audio.playMysteryBoxRoll();
    ctx.onStatIncrement('mysteryBoxUses');
  }

  private shouldTriggerTeddy(usesAtPad: number): boolean {
    if (usesAtPad < 4) return false;
    const chances = [0.25, 0.45, 0.75, 1.0];
    const idx = Math.min(chances.length - 1, usesAtPad - 4);
    return Math.random() < chances[idx];
  }

  private pickRandomBoxWeapon(player: PlayerState): WeaponId {
    const ownedIds = new Set(player.weapons.map((w) => w.id));
    let pool = MYSTERY_BOX_POOL.filter((id) => !ownedIds.has(id));
    if (pool.length === 0) {
      pool = MYSTERY_BOX_POOL;
    }

    let totalWeight = 0;
    for (const id of pool) {
      totalWeight += Math.max(1, WEAPONS[id].boxWeight);
    }

    let roll = Math.random() * totalWeight;
    for (const id of pool) {
      roll -= Math.max(1, WEAPONS[id].boxWeight);
      if (roll <= 0) return id;
    }
    return pool[0];
  }

  private claimMysteryBoxWeapon(ctx: InteractContext): void {
    if (this.mysteryBox.state !== 'ready' || !this.mysteryBox.rolledWeaponId) return;

    const inst = createWeaponInstance(this.mysteryBox.rolledWeaponId, false);
    this.giveWeaponToPlayer(ctx, inst);
    ctx.audio.playPurchase();

    const pad = this.builtMap.mysteryBoxPads[this.rollingPadIndex];
    if (pad) {
      this.clearChildren(pad.weaponMount);
      pad.weaponMount.position.y = this.mountBaseY[this.rollingPadIndex];
    }

    this.mysteryBox.state = 'idle';
    this.mysteryBox.timer = 0;
    this.mysteryBox.rolledWeaponId = null;
    this.rollDisplayWeapon = null;
  }

  private updateMysteryBox(dt: number, ctx: InteractContext): void {
    const pad = this.builtMap.mysteryBoxPads[this.rollingPadIndex];

    if (this.mysteryBox.state === 'rolling') {
      this.mysteryBox.timer -= dt;
      const elapsed = MYSTERY_BOX_ROLL_DURATION - Math.max(0, this.mysteryBox.timer);
      const progress = Math.min(1, elapsed / MYSTERY_BOX_ROLL_DURATION);

      // Cycle floating 3D weapon silhouettes upward, slowing as roll finishes
      const cycleInterval = 0.065 + progress * progress * 0.22;
      this.rollCycleTimer -= dt;
      if (this.rollCycleTimer <= 0 && pad) {
        this.rollCycleTimer = cycleInterval;
        let nextId = MYSTERY_BOX_POOL[Math.floor(Math.random() * MYSTERY_BOX_POOL.length)];
        if (nextId === this.rollDisplayWeapon && MYSTERY_BOX_POOL.length > 1) {
          const idx = (MYSTERY_BOX_POOL.indexOf(nextId) + 1) % MYSTERY_BOX_POOL.length;
          nextId = MYSTERY_BOX_POOL[idx];
        }
        this.rollDisplayWeapon = nextId;
        this.mountPreviewMesh(pad.weaponMount, this.getWeaponPreviewMesh(nextId, false));
      }

      if (pad) {
        const easeOut = 1 - Math.pow(1 - progress, 2);
        pad.weaponMount.position.y = this.mountBaseY[this.rollingPadIndex] + 0.1 + easeOut * 0.68;
        pad.weaponMount.rotation.y += dt * 3.4;
      }

      if (this.mysteryBox.timer <= 0) {
        if (this.willBeTeddy) {
          this.mysteryBox.state = 'teddy';
          this.mysteryBox.timer = MYSTERY_BOX_TEDDY_DURATION;
          if (pad) {
            this.mountPreviewMesh(pad.weaponMount, this.getTeddyBearMesh());
          }
          ctx.audio.playTeddyLaugh();
          ctx.player.points += MYSTERY_BOX_COST;
          ctx.onPointsPopup(MYSTERY_BOX_COST, 'BOX REFUND', false);
          ctx.onAnnounce({
            title: 'BYE BYE!',
            subtitle: 'Mystery Box Relocating...',
            accent: 'blood',
            duration: 3.2,
          });
        } else {
          this.mysteryBox.state = 'ready';
          this.mysteryBox.timer = MYSTERY_BOX_CLAIM_DURATION;
          if (pad && this.mysteryBox.rolledWeaponId) {
            this.mountPreviewMesh(
              pad.weaponMount,
              this.getWeaponPreviewMesh(this.mysteryBox.rolledWeaponId, false)
            );
          }
        }
      }
    } else if (this.mysteryBox.state === 'ready') {
      this.mysteryBox.timer -= dt;
      if (pad) {
        // Slowly sink back into the box over the final 6 seconds if unclaimed
        const sinkFrac =
          this.mysteryBox.timer < 6.0 ? Math.max(0, 1 - this.mysteryBox.timer / 6.0) : 0;
        const hover = Math.sin(this.animTime * 4.0) * 0.045;
        pad.weaponMount.position.y =
          this.mountBaseY[this.rollingPadIndex] + 0.78 - sinkFrac * 0.65 + hover;
        pad.weaponMount.rotation.y += dt * 1.4;
      }

      if (this.mysteryBox.timer <= 0) {
        if (pad) {
          this.clearChildren(pad.weaponMount);
          pad.weaponMount.position.y = this.mountBaseY[this.rollingPadIndex];
        }
        this.mysteryBox.state = 'idle';
        this.mysteryBox.timer = 0;
        this.mysteryBox.rolledWeaponId = null;
        this.rollDisplayWeapon = null;
      }
    } else if (this.mysteryBox.state === 'teddy') {
      this.mysteryBox.timer -= dt;
      const p = 1 - Math.max(0, this.mysteryBox.timer / MYSTERY_BOX_TEDDY_DURATION);
      if (pad) {
        // Teddy floats mockingly upward toward the skybeam
        pad.weaponMount.position.y = this.mountBaseY[this.rollingPadIndex] + 0.78 + p * 1.85;
        pad.weaponMount.rotation.y += dt * 5.0;
      }

      if (this.mysteryBox.timer <= 0) {
        if (pad) {
          this.clearChildren(pad.weaponMount);
          pad.weaponMount.position.y = this.mountBaseY[this.rollingPadIndex];
        }
        this.mysteryBox.state = 'relocating';
        this.mysteryBox.timer = MYSTERY_BOX_RELOCATE_DURATION;
      }
    } else if (this.mysteryBox.state === 'relocating') {
      this.mysteryBox.timer -= dt;
      if (this.mysteryBox.timer <= 0) {
        const nextIdx = this.chooseNextMysteryBoxPad(ctx.unlockedZones);
        this.mysteryBox.activePadIndex = nextIdx;
        this.rollingPadIndex = nextIdx;
        this.mysteryBox.usesAtCurrentPad = 0;
        this.mysteryBox.state = 'idle';
        this.mysteryBox.timer = 0;
        this.willBeTeddy = false;
      }
    }

    this.syncMysteryBoxVisibility(dt);
  }

  private chooseNextMysteryBoxPad(unlockedZones: Set<ZoneId>): number {
    const pads = this.builtMap.mysteryBoxPads;
    if (pads.length <= 1) return 0;

    const otherIndices: number[] = [];
    const unlockedOtherIndices: number[] = [];
    for (let i = 0; i < pads.length; i++) {
      if (i === this.mysteryBox.activePadIndex) continue;
      otherIndices.push(i);
      if (unlockedZones.has(pads[i].def.zone)) {
        unlockedOtherIndices.push(i);
      }
    }

    const pool = unlockedOtherIndices.length > 0 ? unlockedOtherIndices : otherIndices;
    return pool[Math.floor(Math.random() * pool.length)];
  }

  private syncMysteryBoxVisibility(dt: number): void {
    const pads = this.builtMap.mysteryBoxPads;
    const isBusy = this.mysteryBox.state !== 'idle';

    for (let i = 0; i < pads.length; i++) {
      const pad = pads[i];
      const isPrimary = i === this.mysteryBox.activePadIndex;
      const isRollingHere = isBusy && i === this.rollingPadIndex;
      const relocatingAway = this.mysteryBox.state === 'relocating' && i === this.rollingPadIndex;

      const isPresent =
        !relocatingAway && (isPrimary || this.mysteryBox.fireSaleActive || isRollingHere);

      pad.boxGroup.visible = isPresent;
      pad.beam.visible = isPresent;

      if (isPresent) {
        pad.beam.rotation.y += dt * 0.55;
      }

      // Smooth lid open/close angle
      const lidShouldOpen =
        isRollingHere &&
        (this.mysteryBox.state === 'rolling' ||
          this.mysteryBox.state === 'ready' ||
          this.mysteryBox.state === 'teddy');
      const targetLid = lidShouldOpen ? 1 : 0;
      if (dt > 0) {
        this.lidOpenProgress[i] += (targetLid - this.lidOpenProgress[i]) * Math.min(1, dt * 6.0);
      } else {
        this.lidOpenProgress[i] = targetLid;
      }
      pad.lid.rotation.x = -this.lidOpenProgress[i] * 1.45;

      // Dynamic golden/cyan/crimson box glow light (Three.js physical light units)
      if (!isPresent) {
        pad.light.intensity = 0;
      } else if (isRollingHere && this.mysteryBox.state === 'teddy') {
        pad.light.color.setHex(0xff2233);
        pad.light.intensity = 28.0 + Math.sin(this.animTime * 18) * 8.0;
      } else if (isRollingHere) {
        pad.light.color.setHex(0xffe066);
        pad.light.intensity = 26.0 + Math.sin(this.animTime * 10) * 6.0;
      } else {
        pad.light.color.setHex(this.mysteryBox.fireSaleActive ? 0x38bdf8 : 0xffc857);
        pad.light.intensity = 15.0 + Math.sin(this.animTime * 2.5 + i) * 2.5;
      }
    }
  }

  // ==========================================================================
  // Pack-a-Punch State Machine & Visuals
  // ==========================================================================

  private tryStartPackAPunch(ctx: InteractContext): void {
    if (!ctx.powerOn || this.packAPunch.state !== 'idle') {
      ctx.audio.playDenied();
      return;
    }

    const player = ctx.player;
    const active = player.weapons[player.activeWeaponIndex];
    if (!active) {
      ctx.audio.playDenied();
      return;
    }

    const currentTier = getWeaponPapTier(active);
    const nextCost = getPapNextCost(active);
    if (nextCost === null) {
      ctx.audio.playDenied();
      return;
    }

    const nextTier = (currentTier + 1) as 1 | 2 | 3;
    const tierRoman = getPapTierRoman(nextTier);
    if (!this.spendPoints(ctx, nextCost, `PACK-A-PUNCH ${tierRoman}`)) return;

    // Remove weapon temporarily while machine upgrades it (switch to other weapon or melee-only)
    player.weapons.splice(player.activeWeaponIndex, 1);
    if (player.weapons.length > 0) {
      player.activeWeaponIndex = Math.min(player.activeWeaponIndex, player.weapons.length - 1);
    } else {
      player.activeWeaponIndex = 0;
    }
    ctx.onWeaponChanged();

    // Advances papTier (0->1, 1->2, 2->3), sets upgraded = true, preserves ammoMod, and refills to new tier capacity
    const upgraded = createWeaponInstance(active.id, true, nextTier, active.ammoMod);
    this.packAPunch.weaponInstance = upgraded;
    this.packAPunch.state = 'upgrading';
    this.packAPunch.timer = PAP_UPGRADE_DURATION;
    this.papSparkTimer = 0;

    this.mountPreviewMesh(
      this.builtMap.packAPunch.slotMount,
      this.getWeaponPreviewMesh(active.id, currentTier > 0)
    );

    ctx.audio.playPackAPunch('start');
    ctx.onStatIncrement('packAPunches');
  }

  private claimPackAPunchWeapon(ctx: InteractContext): void {
    if (this.packAPunch.state !== 'ready' || !this.packAPunch.weaponInstance) return;

    const upgraded = this.packAPunch.weaponInstance;
    this.giveWeaponToPlayer(ctx, upgraded);
    ctx.audio.playPurchase();

    this.clearChildren(this.builtMap.packAPunch.slotMount);
    this.builtMap.packAPunch.slotMount.position.copy(this.papSlotBasePos);
    this.builtMap.packAPunch.slotMount.rotation.set(0, 0, 0);

    this.packAPunch.weaponInstance = null;
    this.packAPunch.state = 'idle';
    this.packAPunch.timer = 0;
  }

  private updatePackAPunch(dt: number, ctx: InteractContext): void {
    const papObj = this.builtMap.packAPunch;

    if (this.packAPunch.state === 'upgrading') {
      this.packAPunch.timer -= dt;
      const p = 1 - Math.max(0, this.packAPunch.timer / PAP_UPGRADE_DURATION);

      // Pull weapon inward & vibrate with Pack-a-Punch forge energy
      const jitterX = (Math.random() - 0.5) * 0.035;
      const jitterY = (Math.random() - 0.5) * 0.035;
      const retract = Math.sin(p * Math.PI) * 0.25;
      papObj.slotMount.position.set(
        this.papSlotBasePos.x + jitterX,
        this.papSlotBasePos.y + jitterY,
        this.papSlotBasePos.z - retract
      );
      papObj.slotMount.rotation.y += dt * 7.5;

      // Intense forge pulse + periodic sparks
      papObj.light.color.setHex(0xc084fc);
      papObj.light.intensity = 34.0 + Math.sin(this.animTime * 24) * 10.0;
      papObj.glowMat.emissiveIntensity = 1.9 + Math.sin(this.animTime * 24) * 0.8;

      this.papSparkTimer -= dt;
      if (this.papSparkTimer <= 0) {
        this.papSparkTimer = 0.26;
        const sparkPos = new THREE.Vector3();
        papObj.slotMount.getWorldPosition(sparkPos);
        ctx.vfx.spawnSparks(sparkPos, 6);
      }

      if (this.packAPunch.timer <= 0 && this.packAPunch.weaponInstance) {
        this.packAPunch.state = 'ready';
        this.packAPunch.timer = PAP_CLAIM_DURATION;

        this.mountPreviewMesh(
          papObj.slotMount,
          this.getWeaponPreviewMesh(this.packAPunch.weaponInstance.id, true)
        );
        papObj.slotMount.position.copy(this.papSlotBasePos);

        const papName = getWeaponDisplayName(this.packAPunch.weaponInstance);
        const papTier = Math.max(1, getWeaponPapTier(this.packAPunch.weaponInstance)) as 1 | 2 | 3;
        const tierRoman = getPapTierRoman(papTier);
        ctx.audio.playPackAPunch('ready');
        ctx.onAnnounce({
          title: `PACK-A-PUNCH TIER ${tierRoman}`,
          subtitle: `Claim ${papName}`,
          accent: 'cyan',
          duration: 3.4,
        });
      }
    } else if (this.packAPunch.state === 'ready') {
      this.packAPunch.timer -= dt;

      // Present gleaming upgraded weapon forward out of the slot
      papObj.slotMount.position.set(
        this.papSlotBasePos.x,
        this.papSlotBasePos.y + Math.sin(this.animTime * 3.8) * 0.04,
        this.papSlotBasePos.z + 0.22
      );
      papObj.slotMount.rotation.y += dt * 1.8;

      papObj.light.color.setHex(0x38bdf8);
      papObj.light.intensity = 30.0 + Math.sin(this.animTime * 6) * 5.0;
      papObj.glowMat.emissiveIntensity = 1.65 + Math.sin(this.animTime * 6) * 0.35;

      // Auto-return weapon cleanly on timeout so solo players never lose their gun
      if (this.packAPunch.timer <= 0 && this.packAPunch.weaponInstance) {
        const upgraded = this.packAPunch.weaponInstance;
        this.giveWeaponToPlayer(ctx, upgraded);
        ctx.audio.playPurchase();
        ctx.onAnnounce({
          title: 'UPGRADED WEAPON RETURNED',
          subtitle: getWeaponDisplayName(upgraded),
          accent: 'cyan',
          duration: 2.6,
        });

        this.clearChildren(papObj.slotMount);
        papObj.slotMount.position.copy(this.papSlotBasePos);
        papObj.slotMount.rotation.set(0, 0, 0);
        this.packAPunch.weaponInstance = null;
        this.packAPunch.state = 'idle';
        this.packAPunch.timer = 0;
      }
    } else {
      // Restore base cyan hue; MapBuilder's updateMapEnvironment drives idle intensity
      papObj.light.color.setHex(0x3ce8ff);
    }
  }

  // ==========================================================================
  // Procedural 3D Mini Weapon & Teddy Bear Preview Meshes
  // ==========================================================================

  private clearChildren(group: THREE.Group): void {
    while (group.children.length > 0) {
      group.remove(group.children[0]);
    }
  }

  private mountPreviewMesh(mount: THREE.Group, preview: THREE.Group): void {
    if (preview.parent && preview.parent !== mount) {
      preview.parent.remove(preview);
    }
    this.clearChildren(mount);
    mount.add(preview);
  }

  private getWeaponPreviewMesh(weaponId: WeaponId, upgraded: boolean): THREE.Group {
    const key = `${weaponId}_${upgraded ? 'pap' : 'std'}`;
    const cached = this.weaponMeshCache.get(key);
    if (cached) return cached;

    const glbTemplate = this.assets?.weapons?.[weaponId];
    const mesh = glbTemplate
      ? this.buildGlbWeaponPreview(glbTemplate, weaponId, upgraded)
      : this.buildMiniWeaponMesh(weaponId, upgraded);
    this.weaponMeshCache.set(key, mesh);
    return mesh;
  }

  private buildGlbWeaponPreview(
    template: THREE.Group,
    weaponId: WeaponId,
    upgraded: boolean
  ): THREE.Group {
    const wrapper = new THREE.Group();
    const model = cloneModelWithUniqueMaterials(template);

    // Orient weapon horizontally across the box width (-Z muzzle -> +X)
    model.rotation.y = -Math.PI * 0.5;
    model.updateMatrixWorld(true);

    // Normalize size & center cleanly around origin
    const box = new THREE.Box3().setFromObject(model);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.01);
    const targetSpan =
      weaponId === 'm1911' || weaponId === 'raygun'
        ? 0.52
        : weaponId === 'raygun_mk2'
          ? 0.64
          : 0.92;
    const scale = targetSpan / maxDim;

    model.position.sub(center);
    const pivot = new THREE.Group();
    pivot.add(model);
    pivot.scale.setScalar(scale);
    wrapper.add(pivot);

    if (upgraded) {
      const papTex = this.assets?.textures.papCamo ?? this.builtMap.textures.papCamo;
      model.traverse((obj) => {
        if (!(obj instanceof THREE.Mesh)) return;
        const lowerName = obj.name.toLowerCase();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (!(mat instanceof THREE.MeshStandardMaterial)) continue;
          if (lowerName.startsWith('camo_')) {
            if (papTex) {
              mat.map = papTex;
              mat.color.setHex(0xffffff);
            }
            mat.emissive.setHex(0x6d28d9);
            mat.emissiveIntensity = 0.55;
            mat.metalness = Math.max(mat.metalness, 0.72);
            mat.needsUpdate = true;
          } else if (lowerName.startsWith('glow_')) {
            mat.emissive.setHex(
              weaponId === 'raygun' || weaponId === 'raygun_mk2' ? 0xff1e42 : 0x38bdf8
            );
            mat.emissiveIntensity = 1.6;
            mat.needsUpdate = true;
          }
        }
      });

      const auraRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.32, 0.012, 6, 18),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.7,
        })
      );
      auraRing.rotation.x = Math.PI * 0.5;
      wrapper.add(auraRing);
    }

    return wrapper;
  }

  private buildMiniWeaponMesh(weaponId: WeaponId, upgraded: boolean): THREE.Group {
    const spec = WEAPONS[weaponId];
    const group = new THREE.Group();

    const bodyMat = new THREE.MeshStandardMaterial({
      color: upgraded ? 0xd8b4fe : spec.colorAccent,
      emissive: upgraded ? 0x7c3aed : spec.colorAccent,
      emissiveIntensity: upgraded ? 0.65 : 0.25,
      metalness: 0.78,
      roughness: 0.26,
    });
    const metalMat = new THREE.MeshStandardMaterial({
      color: upgraded ? 0x93c5fd : 0x334155,
      emissive: upgraded ? 0x2563eb : 0x111827,
      emissiveIntensity: upgraded ? 0.5 : 0.15,
      metalness: 0.85,
      roughness: 0.25,
    });
    const glowMat = new THREE.MeshBasicMaterial({
      color: upgraded
        ? 0xff2a5f
        : weaponId === 'thundergun' || weaponId === 'wunderwaffe'
          ? 0x38bdf8
          : 0x39ff14,
    });

    if (spec.weaponClass === 'wonder_ray' || spec.weaponClass === 'wonder_ray_burst') {
      // Iconic retro Ray Gun / Ray Gun Mark II silhouette
      const isMk2 = spec.weaponClass === 'wonder_ray_burst';
      const body = new THREE.Mesh(
        new THREE.CylinderGeometry(isMk2 ? 0.055 : 0.065, 0.075, isMk2 ? 0.56 : 0.42, 10),
        bodyMat
      );
      body.rotation.z = Math.PI * 0.5;
      group.add(body);

      const grip = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.19, 0.06), metalMat);
      grip.position.set(-0.14, -0.11, 0);
      grip.rotation.z = 0.26;
      group.add(grip);

      // Glowing plasma coil rings around barrel
      for (let i = 0; i < 3; i++) {
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(0.085 - i * 0.012, 0.014, 6, 14),
          glowMat
        );
        ring.rotation.y = Math.PI * 0.5;
        ring.position.set(0.05 + i * 0.1, 0, 0);
        group.add(ring);
      }
      const tip = new THREE.Mesh(new THREE.SphereGeometry(0.04, 8, 8), glowMat);
      tip.position.set(isMk2 ? 0.34 : 0.28, 0, 0);
      group.add(tip);
    } else if (spec.weaponClass === 'wonder_waffle') {
      // Wunderwaffe DG-2 Tesla lightning rifle with glowing Element-115 vacuum bulbs
      const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.12, 0.1), metalMat);
      const stock = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.1, 0.07), bodyMat);
      stock.position.set(-0.36, -0.02, 0);
      const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.04, 0.42, 10), metalMat);
      barrel.rotation.z = Math.PI * 0.5;
      barrel.position.set(0.42, 0.01, 0);
      group.add(chassis, stock, barrel);

      for (let i = 0; i < 3; i++) {
        const bulb = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.12, 8), glowMat);
        bulb.position.set(-0.08 + i * 0.11, 0.1, 0);
        group.add(bulb);
      }
      const emitter = new THREE.Mesh(new THREE.TorusGeometry(0.07, 0.014, 6, 14), glowMat);
      emitter.rotation.y = Math.PI * 0.5;
      emitter.position.set(0.6, 0.01, 0);
      group.add(emitter);
    } else if (spec.weaponClass === 'wonder_thunder') {
      // Massive cylindrical Thundergun cannon
      const drum = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.68, 12), metalMat);
      drum.rotation.z = Math.PI * 0.5;
      group.add(drum);

      const muzzle = new THREE.Mesh(new THREE.CylinderGeometry(0.135, 0.12, 0.14, 12), bodyMat);
      muzzle.rotation.z = Math.PI * 0.5;
      muzzle.position.set(0.36, 0, 0);
      group.add(muzzle);

      for (let i = -1; i <= 1; i++) {
        const band = new THREE.Mesh(new THREE.TorusGeometry(0.125, 0.015, 6, 14), glowMat);
        band.rotation.y = Math.PI * 0.5;
        band.position.set(i * 0.16, 0, 0);
        group.add(band);
      }
      const grip = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.18, 0.08), metalMat);
      grip.position.set(-0.18, -0.14, 0);
      group.add(grip);
    } else if (spec.weaponClass === 'pistol') {
      const slide = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.09, 0.06), metalMat);
      slide.position.set(0.02, 0.03, 0);
      const grip = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.18, 0.055), bodyMat);
      grip.position.set(-0.09, -0.09, 0);
      grip.rotation.z = 0.22;
      group.add(slide, grip);
    } else if (spec.weaponClass === 'sniper') {
      const receiver = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.09, 0.07), bodyMat);
      const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.022, 0.58, 8), metalMat);
      barrel.rotation.z = Math.PI * 0.5;
      barrel.position.set(0.44, 0.02, 0);
      const stock = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.12, 0.06), bodyMat);
      stock.position.set(-0.34, -0.02, 0);
      const scope = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.026, 0.26, 8), metalMat);
      scope.rotation.z = Math.PI * 0.5;
      scope.position.set(0.04, 0.11, 0);
      group.add(receiver, barrel, stock, scope);
    } else if (spec.weaponClass === 'shotgun') {
      const receiver = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.1, 0.075), metalMat);
      const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.48, 8), metalMat);
      barrel.rotation.z = Math.PI * 0.5;
      barrel.position.set(0.38, 0.03, 0);
      const pump = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.065, 0.07), bodyMat);
      pump.position.set(0.28, -0.03, 0);
      const stock = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.11, 0.065), bodyMat);
      stock.position.set(-0.3, -0.04, 0);
      stock.rotation.z = 0.15;
      group.add(receiver, barrel, pump, stock);
    } else if (spec.weaponClass === 'lmg') {
      const receiver = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.12, 0.09), metalMat);
      const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.028, 0.44, 8), metalMat);
      barrel.rotation.z = Math.PI * 0.5;
      barrel.position.set(0.42, 0.02, 0);
      const drumMag = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.095, 0.11, 12), bodyMat);
      drumMag.rotation.x = Math.PI * 0.5;
      drumMag.position.set(0.06, -0.11, 0);
      const stock = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.11, 0.07), bodyMat);
      stock.position.set(-0.34, -0.02, 0);
      group.add(receiver, barrel, drumMag, stock);
    } else {
      // Rifle / SMG classic silhouette
      const isSmg = spec.weaponClass === 'smg';
      const receiver = new THREE.Mesh(
        new THREE.BoxGeometry(isSmg ? 0.36 : 0.44, 0.1, 0.07),
        bodyMat
      );
      const barrel = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.022, isSmg ? 0.26 : 0.38, 8),
        metalMat
      );
      barrel.rotation.z = Math.PI * 0.5;
      barrel.position.set(isSmg ? 0.28 : 0.38, 0.015, 0);
      const mag = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.2, 0.048), metalMat);
      mag.position.set(0.06, -0.12, 0);
      mag.rotation.z = 0.18;
      const stock = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.1, 0.06), bodyMat);
      stock.position.set(isSmg ? -0.26 : -0.32, -0.02, 0);
      const grip = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.14, 0.05), metalMat);
      grip.position.set(-0.11, -0.1, 0);
      grip.rotation.z = 0.25;
      group.add(receiver, barrel, mag, stock, grip);
    }

    if (upgraded) {
      // Add subtle Pack-a-Punch glowing aura ring around upgraded gun
      const auraRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.32, 0.012, 6, 18),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.7,
        })
      );
      auraRing.rotation.x = Math.PI * 0.5;
      group.add(auraRing);
    }

    return group;
  }

  private getTeddyBearMesh(): THREE.Group {
    if (this.teddyMesh) return this.teddyMesh;

    const glbTeddy = this.assets?.props.teddy_bear;
    if (glbTeddy) {
      const wrapper = new THREE.Group();
      const model = cloneModelWithUniqueMaterials(glbTeddy);
      model.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(model);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const maxDim = Math.max(size.x, size.y, size.z, 0.01);
      const scale = 0.48 / maxDim;
      model.position.sub(center);
      const pivot = new THREE.Group();
      pivot.add(model);
      pivot.scale.setScalar(scale);
      wrapper.add(pivot);
      this.teddyMesh = wrapper;
      return wrapper;
    }

    const teddy = new THREE.Group();
    const furMat = new THREE.MeshStandardMaterial({
      color: 0x8b5a2b,
      emissive: 0x2c1406,
      emissiveIntensity: 0.35,
      roughness: 0.85,
    });
    const snoutMat = new THREE.MeshStandardMaterial({
      color: 0xc99c6e,
      roughness: 0.8,
    });
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff1e2d });

    // Torso
    const torso = new THREE.Mesh(new THREE.SphereGeometry(0.16, 12, 10), furMat);
    torso.scale.set(1.0, 1.15, 0.85);
    torso.position.y = -0.04;
    teddy.add(torso);

    // Head
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.14, 12, 10), furMat);
    head.position.y = 0.19;
    teddy.add(head);

    // Ears
    const earGeo = new THREE.SphereGeometry(0.052, 8, 8);
    const earL = new THREE.Mesh(earGeo, furMat);
    earL.position.set(-0.11, 0.3, 0);
    const earR = new THREE.Mesh(earGeo, furMat);
    earR.position.set(0.11, 0.3, 0);
    teddy.add(earL, earR);

    // Snout + nose
    const snout = new THREE.Mesh(new THREE.SphereGeometry(0.055, 8, 8), snoutMat);
    snout.position.set(0, 0.16, 0.11);
    teddy.add(snout);

    // Glowing ominous red button eyes
    const eyeGeo = new THREE.SphereGeometry(0.022, 8, 8);
    const eyeL = new THREE.Mesh(eyeGeo, eyeMat);
    eyeL.position.set(-0.05, 0.22, 0.12);
    const eyeR = new THREE.Mesh(eyeGeo, eyeMat);
    eyeR.position.set(0.05, 0.22, 0.12);
    teddy.add(eyeL, eyeR);

    // Arms & legs
    const limbGeo = new THREE.SphereGeometry(0.065, 8, 8);
    const armL = new THREE.Mesh(limbGeo, furMat);
    armL.scale.set(1.25, 0.8, 0.8);
    armL.position.set(-0.19, 0.02, 0.04);
    const armR = new THREE.Mesh(limbGeo, furMat);
    armR.scale.set(1.25, 0.8, 0.8);
    armR.position.set(0.19, 0.02, 0.04);
    const legL = new THREE.Mesh(limbGeo, furMat);
    legL.scale.set(0.85, 0.85, 1.35);
    legL.position.set(-0.09, -0.2, 0.08);
    const legR = new THREE.Mesh(limbGeo, furMat);
    legR.scale.set(0.85, 0.85, 1.35);
    legR.position.set(0.09, -0.2, 0.08);
    teddy.add(armL, armR, legL, legR);

    this.teddyMesh = teddy;
    return teddy;
  }
}
