import type {
  AmmoModId,
  AmmoModSpec,
  WeaponId,
  WeaponInstance,
  WeaponSpec,
} from '../types';

export const PAP_TIER_COSTS: readonly [number, number, number] = [5000, 12000, 25000];
export const AMMO_MOD_COST = 2000;

export const AMMO_MODS: Record<Exclude<AmmoModId, 'none'>, AmmoModSpec> = {
  dead_wire: {
    id: 'dead_wire',
    name: 'Dead Wire',
    shortLabel: 'WIRE',
    description: 'Arcs high-voltage lightning across 4 nearby zombies, stunning them for 1.5s.',
    cost: AMMO_MOD_COST,
    cooldown: 8.0,
    colorHex: '#38bdf8',
    colorNum: 0x38bdf8,
  },
  cryofreeze: {
    id: 'cryofreeze',
    name: 'Cryofreeze',
    shortLabel: 'CRYO',
    description: 'Chills targets (-40% speed, +25% damage taken for 3.5s). Strong vs Hellhounds & Panzer.',
    cost: AMMO_MOD_COST,
    cooldown: 4.5,
    colorHex: '#67e8f9',
    colorNum: 0x67e8f9,
  },
  napalm_burst: {
    id: 'napalm_burst',
    name: 'Napalm Burst',
    shortLabel: 'BURN',
    description: 'Ignites enemies for heavy burn damage over 4s and spreads to nearby zombies on death.',
    cost: AMMO_MOD_COST,
    cooldown: 7.0,
    colorHex: '#fb923c',
    colorNum: 0xfb923c,
  },
  shatter_blast: {
    id: 'shatter_blast',
    name: 'Shatter Blast',
    shortLabel: 'BLAST',
    description: 'Detonates an armor-shattering shockwave that destroys Brute and Boss armor plates.',
    cost: AMMO_MOD_COST,
    cooldown: 9.0,
    colorHex: '#facc15',
    colorNum: 0xfacc15,
  },
};

export const AMMO_MOD_ORDER: readonly Exclude<AmmoModId, 'none'>[] = [
  'dead_wire',
  'cryofreeze',
  'napalm_burst',
  'shatter_blast',
];

export const WEAPONS: Record<WeaponId, WeaponSpec> = {
  m1911: {
    id: 'm1911',
    name: 'M1911',
    papName: 'Mustang & Sally',
    weaponClass: 'pistol',
    fireMode: 'semi',
    damage: 30,
    papDamage: 260,
    headshotMultiplier: 1.8,
    rpm: 420,
    papRpm: 480,
    magSize: 8,
    papMagSize: 12,
    maxReserve: 80,
    papMaxReserve: 64,
    reloadTime: 1.6,
    pellets: 1,
    penetration: 1,
    papPenetration: 1,
    hipSpread: 0.028,
    adsSpread: 0.008,
    adsFov: 65,
    recoilPitch: 0.022,
    recoilYaw: 0.008,
    moveSpeedMult: 1.0,
    range: 55,
    papSplashRadius: 3.6,
    papSplashDamage: 1050,
    knockbackForce: 0,
    inMysteryBox: false,
    boxWeight: 0,
    colorAccent: 0x94a3b8,
  },

  m14: {
    id: 'm14',
    name: 'M14',
    papName: 'Mnesia',
    weaponClass: 'rifle',
    fireMode: 'semi',
    damage: 110,
    papDamage: 280,
    headshotMultiplier: 2.6,
    rpm: 360,
    papRpm: 430,
    magSize: 8,
    papMagSize: 16,
    maxReserve: 96,
    papMaxReserve: 192,
    reloadTime: 2.05,
    pellets: 1,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.04,
    adsSpread: 0.004,
    adsFov: 56,
    recoilPitch: 0.034,
    recoilYaw: 0.009,
    moveSpeedMult: 0.96,
    range: 85,
    inMysteryBox: false,
    boxWeight: 0,
    wallCost: 500,
    colorAccent: 0x854d0e,
  },

  olympia: {
    id: 'olympia',
    name: 'Olympia',
    papName: 'Hades',
    weaponClass: 'shotgun',
    fireMode: 'semi',
    damage: 58,
    papDamage: 135,
    headshotMultiplier: 1.5,
    rpm: 220,
    papRpm: 280,
    magSize: 2,
    papMagSize: 2,
    maxReserve: 42,
    papMaxReserve: 68,
    reloadTime: 1.9,
    pellets: 8,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.086,
    adsSpread: 0.054,
    adsFov: 62,
    recoilPitch: 0.065,
    recoilYaw: 0.018,
    moveSpeedMult: 0.97,
    range: 24,
    knockbackForce: 5.5,
    inMysteryBox: false,
    boxWeight: 0,
    wallCost: 500,
    colorAccent: 0x7c2d12,
  },

  mp40: {
    id: 'mp40',
    name: 'MP40',
    papName: 'The Afterburner',
    weaponClass: 'smg',
    fireMode: 'auto',
    damage: 100,
    papDamage: 225,
    headshotMultiplier: 2.0,
    rpm: 545,
    papRpm: 640,
    magSize: 32,
    papMagSize: 64,
    maxReserve: 192,
    papMaxReserve: 288,
    reloadTime: 2.0,
    pellets: 1,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.03,
    adsSpread: 0.008,
    adsFov: 60,
    recoilPitch: 0.015,
    recoilYaw: 0.008,
    moveSpeedMult: 0.99,
    range: 55,
    inMysteryBox: true,
    boxWeight: 8,
    wallCost: 1000,
    colorAccent: 0x64748b,
  },

  stakeout: {
    id: 'stakeout',
    name: 'Stakeout',
    papName: 'Raid',
    weaponClass: 'shotgun',
    fireMode: 'semi',
    damage: 66,
    papDamage: 155,
    headshotMultiplier: 1.55,
    rpm: 96,
    papRpm: 132,
    magSize: 6,
    papMagSize: 10,
    maxReserve: 54,
    papMaxReserve: 90,
    reloadTime: 2.35,
    pellets: 8,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.08,
    adsSpread: 0.046,
    adsFov: 62,
    recoilPitch: 0.072,
    recoilYaw: 0.02,
    moveSpeedMult: 0.95,
    range: 26,
    knockbackForce: 8.5,
    inMysteryBox: true,
    boxWeight: 7,
    wallCost: 1500,
    colorAccent: 0x9a3412,
  },

  ak74u: {
    id: 'ak74u',
    name: 'AK-74u',
    papName: 'AK-74fu2',
    weaponClass: 'smg',
    fireMode: 'auto',
    damage: 110,
    papDamage: 245,
    headshotMultiplier: 2.0,
    rpm: 710,
    papRpm: 800,
    magSize: 20,
    papMagSize: 40,
    maxReserve: 180,
    papMaxReserve: 320,
    reloadTime: 1.9,
    pellets: 1,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.034,
    adsSpread: 0.0085,
    adsFov: 58,
    recoilPitch: 0.019,
    recoilYaw: 0.01,
    moveSpeedMult: 0.98,
    range: 62,
    inMysteryBox: true,
    boxWeight: 8,
    wallCost: 1200,
    colorAccent: 0xb45309,
  },

  stg44: {
    id: 'stg44',
    name: 'STG-44',
    papName: 'Spatz-447+',
    weaponClass: 'rifle',
    fireMode: 'auto',
    damage: 120,
    papDamage: 265,
    headshotMultiplier: 2.2,
    rpm: 590,
    papRpm: 690,
    magSize: 30,
    papMagSize: 60,
    maxReserve: 210,
    papMaxReserve: 390,
    reloadTime: 2.15,
    pellets: 1,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.034,
    adsSpread: 0.0055,
    adsFov: 54,
    recoilPitch: 0.016,
    recoilYaw: 0.008,
    moveSpeedMult: 0.95,
    range: 75,
    inMysteryBox: true,
    boxWeight: 8,
    wallCost: 1200,
    colorAccent: 0x78350f,
  },

  ppsh41: {
    id: 'ppsh41',
    name: 'PPSh-41',
    papName: 'The Reaper',
    weaponClass: 'smg',
    fireMode: 'auto',
    damage: 92,
    papDamage: 215,
    headshotMultiplier: 2.0,
    rpm: 1120,
    papRpm: 1300,
    magSize: 71,
    papMagSize: 115,
    maxReserve: 355,
    papMaxReserve: 690,
    reloadTime: 2.3,
    pellets: 1,
    penetration: 1,
    papPenetration: 2,
    hipSpread: 0.038,
    adsSpread: 0.01,
    adsFov: 58,
    recoilPitch: 0.011,
    recoilYaw: 0.009,
    moveSpeedMult: 0.98,
    range: 58,
    inMysteryBox: true,
    boxWeight: 10,
    wallCost: 1800,
    colorAccent: 0xa16207,
  },

  rpk: {
    id: 'rpk',
    name: 'RPK',
    papName: 'R115 Resonator',
    weaponClass: 'lmg',
    fireMode: 'auto',
    damage: 150,
    papDamage: 325,
    headshotMultiplier: 2.2,
    rpm: 720,
    papRpm: 820,
    magSize: 80,
    papMagSize: 120,
    maxReserve: 360,
    papMaxReserve: 540,
    reloadTime: 3.45,
    pellets: 1,
    penetration: 2,
    papPenetration: 3,
    hipSpread: 0.054,
    adsSpread: 0.01,
    adsFov: 56,
    recoilPitch: 0.021,
    recoilYaw: 0.011,
    moveSpeedMult: 0.89,
    range: 85,
    inMysteryBox: true,
    boxWeight: 9,
    colorAccent: 0x92400e,
  },

  mg42: {
    id: 'mg42',
    name: 'MG42',
    papName: 'Barracuda FU-A11',
    weaponClass: 'lmg',
    fireMode: 'auto',
    damage: 138,
    papDamage: 305,
    headshotMultiplier: 2.2,
    rpm: 980,
    papRpm: 1140,
    magSize: 125,
    papMagSize: 150,
    maxReserve: 500,
    papMaxReserve: 750,
    reloadTime: 3.7,
    pellets: 1,
    penetration: 2,
    papPenetration: 3,
    hipSpread: 0.058,
    adsSpread: 0.011,
    adsFov: 55,
    recoilPitch: 0.015,
    recoilYaw: 0.011,
    moveSpeedMult: 0.87,
    range: 90,
    inMysteryBox: true,
    boxWeight: 8,
    colorAccent: 0x52525b,
  },

  galil: {
    id: 'galil',
    name: 'Galil',
    papName: 'Lamentation',
    weaponClass: 'rifle',
    fireMode: 'auto',
    damage: 145,
    papDamage: 335,
    headshotMultiplier: 2.3,
    rpm: 750,
    papRpm: 860,
    magSize: 35,
    papMagSize: 50,
    maxReserve: 350,
    papMaxReserve: 550,
    reloadTime: 2.25,
    pellets: 1,
    penetration: 2,
    papPenetration: 3,
    hipSpread: 0.032,
    adsSpread: 0.0042,
    adsFov: 52,
    recoilPitch: 0.015,
    recoilYaw: 0.007,
    moveSpeedMult: 0.94,
    range: 88,
    inMysteryBox: true,
    boxWeight: 10,
    colorAccent: 0x475569,
  },

  l96a1: {
    id: 'l96a1',
    name: 'L96A1',
    papName: 'L115 Isolator',
    weaponClass: 'sniper',
    fireMode: 'semi',
    damage: 700,
    papDamage: 1750,
    headshotMultiplier: 3.4,
    rpm: 56,
    papRpm: 72,
    magSize: 5,
    papMagSize: 8,
    maxReserve: 50,
    papMaxReserve: 80,
    reloadTime: 2.65,
    pellets: 1,
    penetration: 4,
    papPenetration: 6,
    hipSpread: 0.072,
    adsSpread: 0.001,
    adsFov: 30,
    recoilPitch: 0.08,
    recoilYaw: 0.013,
    moveSpeedMult: 0.92,
    range: 125,
    knockbackForce: 4.5,
    inMysteryBox: true,
    boxWeight: 8,
    colorAccent: 0x3f6212,
  },

  raygun: {
    id: 'raygun',
    name: 'Ray Gun',
    papName: "Porter's X2 Ray Gun",
    weaponClass: 'wonder_ray',
    fireMode: 'auto',
    damage: 1100,
    papDamage: 2400,
    headshotMultiplier: 1.5,
    rpm: 185,
    papRpm: 225,
    magSize: 20,
    papMagSize: 40,
    maxReserve: 160,
    papMaxReserve: 220,
    reloadTime: 2.35,
    pellets: 1,
    penetration: 1,
    papPenetration: 1,
    hipSpread: 0.015,
    adsSpread: 0.004,
    adsFov: 62,
    recoilPitch: 0.03,
    recoilYaw: 0.009,
    moveSpeedMult: 1.0,
    range: 92,
    splashRadius: 3.2,
    papSplashRadius: 4.1,
    splashDamage: 1250,
    papSplashDamage: 2800,
    knockbackForce: 5.0,
    inMysteryBox: true,
    boxWeight: 6,
    colorAccent: 0xdc2626,
  },

  raygun_mk2: {
    id: 'raygun_mk2',
    name: 'Ray Gun Mark II',
    papName: "Porter's Mark II Ray Gun",
    weaponClass: 'wonder_ray_burst',
    fireMode: 'burst',
    burstCount: 3,
    damage: 440,
    papDamage: 960,
    headshotMultiplier: 4.0,
    rpm: 240,
    papRpm: 300,
    magSize: 21,
    papMagSize: 42,
    maxReserve: 162,
    papMaxReserve: 240,
    reloadTime: 2.2,
    pellets: 1,
    penetration: 3,
    papPenetration: 5,
    hipSpread: 0.012,
    adsSpread: 0.0025,
    adsFov: 60,
    recoilPitch: 0.022,
    recoilYaw: 0.006,
    moveSpeedMult: 1.0,
    range: 95,
    knockbackForce: 2.5,
    inMysteryBox: true,
    boxWeight: 6,
    colorAccent: 0x22c55e,
  },

  thundergun: {
    id: 'thundergun',
    name: 'Thundergun',
    papName: 'Zeus Cannon',
    weaponClass: 'wonder_thunder',
    fireMode: 'semi',
    damage: 99999,
    papDamage: 199999,
    headshotMultiplier: 1.0,
    rpm: 62,
    papRpm: 75,
    magSize: 2,
    papMagSize: 4,
    maxReserve: 12,
    papMaxReserve: 24,
    reloadTime: 3.1,
    pellets: 1,
    penetration: 24,
    papPenetration: 24,
    hipSpread: 0.01,
    adsSpread: 0.005,
    adsFov: 64,
    recoilPitch: 0.105,
    recoilYaw: 0.02,
    moveSpeedMult: 0.91,
    range: 17,
    knockbackForce: 18,
    inMysteryBox: true,
    boxWeight: 5,
    colorAccent: 0x38bdf8,
  },

  wunderwaffe: {
    id: 'wunderwaffe',
    name: 'Wunderwaffe DG-2',
    papName: 'Wunderwaffe DG-3 JZ',
    weaponClass: 'wonder_waffle',
    fireMode: 'semi',
    damage: 99999,
    papDamage: 199999,
    headshotMultiplier: 1.0,
    rpm: 68,
    papRpm: 84,
    magSize: 3,
    papMagSize: 6,
    maxReserve: 15,
    papMaxReserve: 30,
    reloadTime: 3.3,
    pellets: 1,
    penetration: 1,
    papPenetration: 1,
    hipSpread: 0.01,
    adsSpread: 0.003,
    adsFov: 60,
    recoilPitch: 0.068,
    recoilYaw: 0.012,
    moveSpeedMult: 0.93,
    range: 65,
    chainTargets: 10,
    papChainTargets: 14,
    knockbackForce: 3.0,
    inMysteryBox: true,
    boxWeight: 5,
    colorAccent: 0x67e8f9,
  },
};

export const MYSTERY_BOX_POOL: WeaponId[] = (Object.keys(WEAPONS) as WeaponId[]).filter(
  (id) => WEAPONS[id].inMysteryBox
);

export function getWeaponPapTier(inst: WeaponInstance): 0 | 1 | 2 | 3 {
  if (typeof inst.papTier === 'number') {
    if (inst.papTier >= 3) return 3;
    if (inst.papTier === 2) return 2;
    if (inst.papTier === 1) return 1;
    return 0;
  }
  return inst.upgraded ? 1 : 0;
}

export function createWeaponInstance(
  id: WeaponId,
  upgraded = false,
  papTier?: 0 | 1 | 2 | 3,
  ammoMod: AmmoModId = 'none'
): WeaponInstance {
  const tier: 0 | 1 | 2 | 3 = papTier !== undefined ? papTier : upgraded ? 1 : 0;
  const inst: WeaponInstance = {
    id,
    upgraded: tier > 0,
    papTier: tier,
    ammoMod,
    ammoInMag: 0,
    reserveAmmo: 0,
  };
  inst.ammoInMag = getWeaponMagSize(inst);
  inst.reserveAmmo = getWeaponMaxReserve(inst);
  return inst;
}

export function getPapNextCost(inst: WeaponInstance): number | null {
  const tier = getWeaponPapTier(inst);
  if (tier >= 3) return null;
  return PAP_TIER_COSTS[tier as 0 | 1 | 2];
}

export function getAmmoCacheCost(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  const isWonder =
    spec.weaponClass === 'wonder_ray' ||
    spec.weaponClass === 'wonder_ray_burst' ||
    spec.weaponClass === 'wonder_thunder' ||
    spec.weaponClass === 'wonder_waffle';
  if (isWonder) {
    return tier >= 2 ? 6000 : 4500;
  }
  if (tier === 0) return 1000;
  if (tier === 1) return 2500;
  if (tier === 2) return 3500;
  return 4500;
}

export function getWeaponDamage(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier === 0) return spec.damage;
  if (tier === 1) return spec.papDamage;
  if (tier === 2) return Math.round(spec.papDamage * 1.65);
  return Math.round(spec.papDamage * 2.45);
}

export function getWeaponRpm(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier === 0) return spec.rpm;
  if (tier === 1) return spec.papRpm;
  if (tier === 2) return Math.round(spec.papRpm * 1.07);
  return Math.round(spec.papRpm * 1.14);
}

export function getWeaponMagSize(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier === 0) return spec.magSize;
  if (tier === 1) return spec.papMagSize;
  if (tier === 2) return Math.max(spec.papMagSize, Math.round(spec.papMagSize * 1.2));
  return Math.max(spec.papMagSize, Math.round(spec.papMagSize * 1.35));
}

export function getWeaponMaxReserve(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier === 0) return spec.maxReserve;
  if (tier === 1) return spec.papMaxReserve;
  if (tier === 2) return Math.round(spec.papMaxReserve * 1.2);
  return Math.round(spec.papMaxReserve * 1.35);
}

export function getWeaponPenetration(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier === 0) return spec.penetration;
  if (tier === 1) return spec.papPenetration;
  return spec.papPenetration + (tier - 1);
}

export function getWeaponDisplayName(inst: WeaponInstance): string {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier === 0) return spec.name;
  if (tier === 1) return spec.papName;
  if (tier === 2) return `${spec.papName} II`;
  return `${spec.papName} III`;
}

export function getWeaponSplash(inst: WeaponInstance): { radius: number; damage: number } | null {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (tier >= 1) {
    const radius = spec.papSplashRadius ?? spec.splashRadius;
    const baseDmg = spec.papSplashDamage ?? spec.splashDamage;
    if (radius && baseDmg) {
      const mult = tier === 1 ? 1.0 : tier === 2 ? 1.55 : 2.25;
      return { radius, damage: Math.round(baseDmg * mult) };
    }
    return null;
  }
  if (spec.splashRadius && spec.splashDamage) {
    return { radius: spec.splashRadius, damage: spec.splashDamage };
  }
  return null;
}

export function getWeaponChainTargets(inst: WeaponInstance): number {
  const spec = WEAPONS[inst.id];
  const tier = getWeaponPapTier(inst);
  if (!spec.chainTargets) return 0;
  if (tier === 0) return spec.chainTargets;
  const base = spec.papChainTargets ?? spec.chainTargets;
  return base + (tier - 1) * 2;
}
