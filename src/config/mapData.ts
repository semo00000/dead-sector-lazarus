import type {
  BarrierWindowDef,
  DoorDef,
  LightDef,
  MapDefinition,
  MysteryBoxPadDef,
  PackAPunchDef,
  PerkMachineDef,
  PowerSwitchDef,
  WallBuyDef,
  WallDef,
  ZoneBounds,
  ZoneId,
} from '../types';

const H = 4.6; // Standard bunker ceiling height
const T = 0.6; // Standard structural wall thickness
const SILL_H = 0.8; // Barrier window sill height
const WIN_TOP = 2.6; // Barrier window opening top
const HEADER_H = H - WIN_TOP; // 2.0m header above window
const HEADER_Y = WIN_TOP + HEADER_H / 2; // 3.6m center
const DOOR_H = 3.6; // Blast door clearance height
const DOOR_LINTEL_H = H - DOOR_H; // 1.0m lintel above doorway
const DOOR_LINTEL_Y = DOOR_H + DOOR_LINTEL_H / 2; // 4.1m center

const ZONES: ZoneBounds[] = [
  {
    id: 'courtyard',
    displayName: 'Spawn Courtyard',
    minX: -12,
    maxX: 12,
    minZ: 2,
    maxZ: 22,
  },
  {
    id: 'armory',
    displayName: 'West Armory',
    minX: -26,
    maxX: -12,
    minZ: -10,
    maxZ: 18,
  },
  {
    id: 'corridor',
    displayName: 'East Mess Hall',
    minX: 12,
    maxX: 26,
    minZ: -10,
    maxZ: 18,
  },
  {
    id: 'generator',
    displayName: 'Generator Hall',
    minX: -12,
    maxX: 12,
    minZ: -24,
    maxZ: 2,
  },
];

const ZONE_NAMES: Record<ZoneId, string> = {
  courtyard: 'Spawn Courtyard',
  armory: 'West Armory',
  corridor: 'East Mess Hall',
  generator: 'Generator Hall',
};

/** Helper to create a wall segment running along X (constant Z). */
function wallX(
  id: string,
  x1: number,
  x2: number,
  z: number,
  zone: ZoneId,
  material: WallDef['material'] = 'concrete',
  h = H,
  y = h / 2,
  d = T
): WallDef {
  return {
    id,
    x: (x1 + x2) / 2,
    y,
    z,
    w: Math.abs(x2 - x1),
    h,
    d,
    material,
    zone,
    blocksBullets: true,
  };
}

/** Helper to create a wall segment running along Z (constant X). */
function wallZ(
  id: string,
  z1: number,
  z2: number,
  x: number,
  zone: ZoneId,
  material: WallDef['material'] = 'concrete',
  h = H,
  y = h / 2,
  w = T
): WallDef {
  return {
    id,
    x,
    y,
    z: (z1 + z2) / 2,
    w,
    h,
    d: Math.abs(z2 - z1),
    material,
    zone,
    blocksBullets: true,
  };
}

const WALLS: WallDef[] = [
  // =========================================================================
  // 1. SOLID DIVIDING WALL BETWEEN COURTYARD (Z=2) AND GENERATOR HALL (Z=2)
  // Forces authentic progression loop through West Armory or East Mess Hall
  // =========================================================================
  wallX('div_courtyard_generator', -11.7, 11.7, 2, 'courtyard', 'concrete'),

  // =========================================================================
  // 2. COURTYARD SOUTH OUTER WALL (Z = 22, X: [-12.3, 12.3])
  // Cutouts for barrier_courtyard_sw (X: [-7.1, -4.9]) & barrier_courtyard_se (X: [4.9, 7.1])
  // =========================================================================
  wallX('ct_south_w', -12.3, -7.1, 22, 'courtyard', 'brick'),
  wallX('ct_south_sw_sill', -7.1, -4.9, 22, 'courtyard', 'concrete', SILL_H, SILL_H / 2),
  wallX('ct_south_sw_hdr', -7.1, -4.9, 22, 'courtyard', 'brick', HEADER_H, HEADER_Y),
  wallX('ct_south_mid', -4.9, 4.9, 22, 'courtyard', 'brick'),
  wallX('ct_south_se_sill', 4.9, 7.1, 22, 'courtyard', 'concrete', SILL_H, SILL_H / 2),
  wallX('ct_south_se_hdr', 4.9, 7.1, 22, 'courtyard', 'brick', HEADER_H, HEADER_Y),
  wallX('ct_south_e', 7.1, 12.3, 22, 'courtyard', 'brick'),

  // =========================================================================
  // 3. GENERATOR HALL NORTH OUTER WALL (Z = -24, X: [-12.3, 12.3])
  // =========================================================================
  wallX('gen_north_wall', -12.3, 12.3, -24, 'generator', 'concrete'),

  // =========================================================================
  // 4. LONGITUDINAL WEST SPINE WALL (X = -12, Z: [-23.7, 21.7])
  // Cutouts:
  //   - barrier_generator_w:   Z: [-18.1, -15.9]
  //   - door_armory_generator: Z: [-8.0, -4.0]  (NO static wall below y=3.6!)
  //   - door_courtyard_armory: Z: [8.0, 12.0]   (NO static wall below y=3.6!)
  //   - barrier_courtyard_w:   Z: [18.9, 21.1]
  // =========================================================================
  wallZ('spine_w_gen_n', -23.7, -18.1, -12, 'generator', 'concrete'),
  wallZ('spine_w_gen_win_sill', -18.1, -15.9, -12, 'generator', 'concrete', SILL_H, SILL_H / 2),
  wallZ('spine_w_gen_win_hdr', -18.1, -15.9, -12, 'generator', 'concrete', HEADER_H, HEADER_Y),
  wallZ('spine_w_gen_mid', -15.9, -8.0, -12, 'generator', 'concrete'),
  wallZ('spine_w_door_ag_hdr', -8.0, -4.0, -12, 'generator', 'metal', DOOR_LINTEL_H, DOOR_LINTEL_Y),
  wallZ('spine_w_center', -4.0, 8.0, -12, 'courtyard', 'concrete'),
  wallZ('spine_w_door_ca_hdr', 8.0, 12.0, -12, 'courtyard', 'metal', DOOR_LINTEL_H, DOOR_LINTEL_Y),
  wallZ('spine_w_ct_s', 12.0, 18.9, -12, 'courtyard', 'brick'),
  wallZ('spine_w_ct_win_sill', 18.9, 21.1, -12, 'courtyard', 'concrete', SILL_H, SILL_H / 2),
  wallZ('spine_w_ct_win_hdr', 18.9, 21.1, -12, 'courtyard', 'brick', HEADER_H, HEADER_Y),
  wallZ('spine_w_ct_corner', 21.1, 21.7, -12, 'courtyard', 'brick'),

  // =========================================================================
  // 5. LONGITUDINAL EAST SPINE WALL (X = +12, Z: [-23.7, 21.7])
  // Cutouts:
  //   - barrier_generator_e:     Z: [-18.1, -15.9]
  //   - door_corridor_generator: Z: [-8.0, -4.0]  (NO static wall below y=3.6!)
  //   - door_courtyard_corridor: Z: [8.0, 12.0]   (NO static wall below y=3.6!)
  //   - barrier_courtyard_e:     Z: [18.9, 21.1]
  // =========================================================================
  wallZ('spine_e_gen_n', -23.7, -18.1, 12, 'generator', 'concrete'),
  wallZ('spine_e_gen_win_sill', -18.1, -15.9, 12, 'generator', 'concrete', SILL_H, SILL_H / 2),
  wallZ('spine_e_gen_win_hdr', -18.1, -15.9, 12, 'generator', 'concrete', HEADER_H, HEADER_Y),
  wallZ('spine_e_gen_mid', -15.9, -8.0, 12, 'generator', 'concrete'),
  wallZ('spine_e_door_cg_hdr', -8.0, -4.0, 12, 'generator', 'metal', DOOR_LINTEL_H, DOOR_LINTEL_Y),
  wallZ('spine_e_center', -4.0, 8.0, 12, 'courtyard', 'concrete'),
  wallZ('spine_e_door_cc_hdr', 8.0, 12.0, 12, 'courtyard', 'metal', DOOR_LINTEL_H, DOOR_LINTEL_Y),
  wallZ('spine_e_ct_s', 12.0, 18.9, 12, 'courtyard', 'brick'),
  wallZ('spine_e_ct_win_sill', 18.9, 21.1, 12, 'courtyard', 'concrete', SILL_H, SILL_H / 2),
  wallZ('spine_e_ct_win_hdr', 18.9, 21.1, 12, 'courtyard', 'brick', HEADER_H, HEADER_Y),
  wallZ('spine_e_ct_corner', 21.1, 21.7, 12, 'courtyard', 'brick'),

  // =========================================================================
  // 6. WEST ARMORY PERIMETER WALLS (X: [-26, -12], Z: [-10, 18])
  // =========================================================================
  wallX('arm_north_wall', -26.3, -12.3, -10, 'armory', 'concrete'),
  wallX('arm_south_wall', -26.3, -12.3, 18, 'armory', 'concrete'),
  // Armory West Outer Wall (X = -26, Z: [-9.7, 17.7])
  // Cutouts: barrier_armory_n (Z: [-4.1, -1.9]), barrier_armory_s (Z: [9.9, 12.1])
  wallZ('arm_west_n', -9.7, -4.1, -26, 'armory', 'brick'),
  wallZ('arm_west_n_sill', -4.1, -1.9, -26, 'armory', 'concrete', SILL_H, SILL_H / 2),
  wallZ('arm_west_n_hdr', -4.1, -1.9, -26, 'armory', 'brick', HEADER_H, HEADER_Y),
  wallZ('arm_west_mid', -1.9, 9.9, -26, 'armory', 'concrete'),
  wallZ('arm_west_s_sill', 9.9, 12.1, -26, 'armory', 'concrete', SILL_H, SILL_H / 2),
  wallZ('arm_west_s_hdr', 9.9, 12.1, -26, 'armory', 'brick', HEADER_H, HEADER_Y),
  wallZ('arm_west_s', 12.1, 17.7, -26, 'armory', 'brick'),

  // =========================================================================
  // 7. EAST MESS HALL / CORRIDOR PERIMETER WALLS (X: [12, 26], Z: [-10, 18])
  // =========================================================================
  wallX('cor_north_wall', 12.3, 26.3, -10, 'corridor', 'concrete'),
  wallX('cor_south_wall', 12.3, 26.3, 18, 'corridor', 'concrete'),
  // Corridor East Outer Wall (X = 26, Z: [-9.7, 17.7])
  // Cutouts: barrier_corridor_n (Z: [-4.1, -1.9]), barrier_corridor_s (Z: [9.9, 12.1])
  wallZ('cor_east_n', -9.7, -4.1, 26, 'corridor', 'brick'),
  wallZ('cor_east_n_sill', -4.1, -1.9, 26, 'corridor', 'concrete', SILL_H, SILL_H / 2),
  wallZ('cor_east_n_hdr', -4.1, -1.9, 26, 'corridor', 'brick', HEADER_H, HEADER_Y),
  wallZ('cor_east_mid', -1.9, 9.9, 26, 'corridor', 'concrete'),
  wallZ('cor_east_s_sill', 9.9, 12.1, 26, 'corridor', 'concrete', SILL_H, SILL_H / 2),
  wallZ('cor_east_s_hdr', 9.9, 12.1, 26, 'corridor', 'brick', HEADER_H, HEADER_Y),
  wallZ('cor_east_s', 12.1, 17.7, 26, 'corridor', 'brick'),

  // =========================================================================
  // 8. INTERIOR PILLARS, COVER, CRATES & SANDBAGS
  // Carefully spaced for clean training loops (min >= 3.2m walkways)
  // =========================================================================

  // --- Courtyard: 4 skylight support pillars + low rubble cover ---
  { id: 'ct_pillar_nw', x: -6.2, y: H / 2, z: 6.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_pillar_ne', x: 6.2, y: H / 2, z: 6.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_pillar_sw', x: -6.2, y: H / 2, z: 17.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_pillar_se', x: 6.2, y: H / 2, z: 17.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  // Weathered low concrete rubble barriers
  { id: 'ct_rubble_sw', x: -2.4, y: 0.48, z: 16.0, w: 2.0, h: 0.96, d: 0.75, material: 'concrete', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_rubble_se', x: 4.0, y: 0.48, z: 13.8, w: 2.0, h: 0.96, d: 0.75, material: 'sandbag', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_crate_ne', x: 9.8, y: 0.55, z: 4.0, w: 1.4, h: 1.1, d: 1.2, material: 'crate', zone: 'courtyard', blocksBullets: true },

  // --- West Armory: 2 central concrete pillars + military ammo crate stacks ---
  { id: 'arm_pillar_n', x: -19.0, y: H / 2, z: -1.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'armory', blocksBullets: true },
  { id: 'arm_pillar_s', x: -19.0, y: H / 2, z: 9.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'armory', blocksBullets: true },
  { id: 'arm_crate_sw_base', x: -23.6, y: 0.55, z: 16.0, w: 1.8, h: 1.1, d: 1.2, material: 'crate', zone: 'armory', blocksBullets: true },
  { id: 'arm_crate_sw_top', x: -23.8, y: 1.5, z: 16.05, w: 0.95, h: 0.8, d: 0.85, material: 'crate', zone: 'armory', blocksBullets: true },
  { id: 'arm_crate_nw', x: -23.6, y: 0.55, z: -8.3, w: 1.6, h: 1.1, d: 1.2, material: 'crate', zone: 'armory', blocksBullets: true },

  // --- East Mess Hall / Corridor: 2 columns + central sandbag emplacement ---
  { id: 'cor_pillar_n', x: 19.0, y: H / 2, z: -1.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'corridor', blocksBullets: true },
  { id: 'cor_pillar_s', x: 19.0, y: H / 2, z: 9.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'corridor', blocksBullets: true },
  { id: 'cor_sandbag_mid', x: 19.0, y: 0.52, z: 4.0, w: 1.2, h: 1.04, d: 3.4, material: 'sandbag', zone: 'corridor', blocksBullets: true },
  { id: 'cor_sandbag_se', x: 23.4, y: 0.5, z: 15.9, w: 2.2, h: 1.0, d: 0.95, material: 'sandbag', zone: 'corridor', blocksBullets: true },
  { id: 'cor_crate_ne', x: 23.6, y: 0.55, z: -8.3, w: 1.5, h: 1.1, d: 1.2, material: 'crate', zone: 'corridor', blocksBullets: true },

  // --- Generator Hall: Central Tesla Turbine Core + PaP Alcove Buttresses + Transformers ---
  { id: 'gen_tesla_core', x: 0.0, y: H / 2, z: -10.0, w: 3.2, h: H, d: 3.2, material: 'metal', zone: 'generator', blocksBullets: true },
  { id: 'gen_pap_buttress_w', x: -3.4, y: H / 2, z: -22.8, w: 0.8, h: H, d: 1.8, material: 'pillar', zone: 'generator', blocksBullets: true },
  { id: 'gen_pap_buttress_e', x: 3.4, y: H / 2, z: -22.8, w: 0.8, h: H, d: 1.8, material: 'pillar', zone: 'generator', blocksBullets: true },
  { id: 'gen_transformer_w', x: -6.8, y: 0.75, z: 0.95, w: 2.2, h: 1.5, d: 1.1, material: 'metal', zone: 'generator', blocksBullets: true },
  { id: 'gen_transformer_e', x: 6.8, y: 0.75, z: 0.95, w: 2.2, h: 1.5, d: 1.1, material: 'metal', zone: 'generator', blocksBullets: true },
];

const DOORS: DoorDef[] = [
  {
    id: 'door_courtyard_armory',
    name: 'West Armory Blast Door',
    x: -12,
    y: DOOR_H / 2,
    z: 10,
    w: 0.55,
    h: DOOR_H,
    d: 4.0,
    cost: 750,
    connects: ['courtyard', 'armory'],
    orientation: 'z',
  },
  {
    id: 'door_courtyard_corridor',
    name: 'East Mess Hall Blast Door',
    x: 12,
    y: DOOR_H / 2,
    z: 10,
    w: 0.55,
    h: DOOR_H,
    d: 4.0,
    cost: 750,
    connects: ['courtyard', 'corridor'],
    orientation: 'z',
  },
  {
    id: 'door_armory_generator',
    name: 'Generator West Gate',
    x: -12,
    y: DOOR_H / 2,
    z: -6,
    w: 0.55,
    h: DOOR_H,
    d: 4.0,
    cost: 1000,
    connects: ['armory', 'generator'],
    orientation: 'z',
  },
  {
    id: 'door_corridor_generator',
    name: 'Generator East Gate',
    x: 12,
    y: DOOR_H / 2,
    z: -6,
    w: 0.55,
    h: DOOR_H,
    d: 4.0,
    cost: 1000,
    connects: ['corridor', 'generator'],
    orientation: 'z',
  },
];

function makeBarrier(
  id: string,
  zone: ZoneId,
  x: number,
  z: number,
  normalX: number,
  normalZ: number
): BarrierWindowDef {
  return {
    id,
    zone,
    x,
    z,
    normalX,
    normalZ,
    spawnPos: {
      x: x - normalX * 3.2,
      y: 0,
      z: z - normalZ * 3.2,
    },
    approachPos: {
      x: x - normalX * 1.15,
      y: 0,
      z: z - normalZ * 1.15,
    },
    insidePos: {
      x: x + normalX * 1.8,
      y: 0,
      z: z + normalZ * 1.8,
    },
  };
}

const BARRIERS: BarrierWindowDef[] = [
  // Courtyard (4 windows: 2 South + West & East flanks)
  makeBarrier('barrier_courtyard_sw', 'courtyard', -6, 22, 0, -1),
  makeBarrier('barrier_courtyard_se', 'courtyard', 6, 22, 0, -1),
  makeBarrier('barrier_courtyard_w', 'courtyard', -12, 20, 1, 0),
  makeBarrier('barrier_courtyard_e', 'courtyard', 12, 20, -1, 0),
  // Armory (2 windows on West exterior wall)
  makeBarrier('barrier_armory_n', 'armory', -26, -3, 1, 0),
  makeBarrier('barrier_armory_s', 'armory', -26, 11, 1, 0),
  // Corridor (2 windows on East exterior wall)
  makeBarrier('barrier_corridor_n', 'corridor', 26, -3, -1, 0),
  makeBarrier('barrier_corridor_s', 'corridor', 26, 11, -1, 0),
  // Generator Hall (2 windows on West & East exterior flanks)
  makeBarrier('barrier_generator_w', 'generator', -12, -17, 1, 0),
  makeBarrier('barrier_generator_e', 'generator', 12, -17, -1, 0),
];

const WALL_BUYS: WallBuyDef[] = [
  // Courtyard (mounted flush on South face of Z=2 dividing wall, Z=2.3)
  {
    id: 'wb_m14',
    weaponId: 'm14',
    cost: 500,
    zone: 'courtyard',
    x: -4.5,
    y: 1.55,
    z: 2.33,
    normalX: 0,
    normalZ: 1,
  },
  {
    id: 'wb_olympia',
    weaponId: 'olympia',
    cost: 500,
    zone: 'courtyard',
    x: 4.5,
    y: 1.55,
    z: 2.33,
    normalX: 0,
    normalZ: 1,
  },
  // Armory
  {
    id: 'wb_mp40',
    weaponId: 'mp40',
    cost: 1000,
    zone: 'armory',
    x: -12.33,
    y: 1.55,
    z: 2.0,
    normalX: -1,
    normalZ: 0,
  },
  {
    id: 'wb_stakeout',
    weaponId: 'stakeout',
    cost: 1500,
    zone: 'armory',
    x: -25.67,
    y: 1.55,
    z: 4.0,
    normalX: 1,
    normalZ: 0,
  },
  // Corridor
  {
    id: 'wb_stg44',
    weaponId: 'stg44',
    cost: 1200,
    zone: 'corridor',
    x: 12.33,
    y: 1.55,
    z: -0.5,
    normalX: 1,
    normalZ: 0,
  },
  {
    id: 'wb_ak74u',
    weaponId: 'ak74u',
    cost: 1200,
    zone: 'corridor',
    x: 25.67,
    y: 1.55,
    z: 4.0,
    normalX: -1,
    normalZ: 0,
  },
];

const PERK_MACHINES: PerkMachineDef[] = [
  {
    id: 'quick_revive',
    zone: 'courtyard',
    x: -11.15,
    z: 5.0,
    rotationY: Math.PI / 2,
  },
  {
    id: 'speed_cola',
    zone: 'armory',
    x: -19.0,
    z: -9.15,
    rotationY: 0,
  },
  {
    id: 'double_tap',
    zone: 'corridor',
    x: 19.0,
    z: -9.15,
    rotationY: 0,
  },
  {
    id: 'stamin_up',
    zone: 'corridor',
    x: 12.85,
    z: 5.5,
    rotationY: Math.PI / 2,
  },
  {
    id: 'juggernog',
    zone: 'generator',
    x: -7.5,
    z: -23.15,
    rotationY: 0,
  },
];

const MYSTERY_BOX_PADS: MysteryBoxPadDef[] = [
  {
    id: 'box_armory',
    zone: 'armory',
    x: -19.0,
    z: 16.95,
    rotationY: Math.PI,
  },
  {
    id: 'box_corridor',
    zone: 'corridor',
    x: 18.5,
    z: 16.95,
    rotationY: Math.PI,
  },
  {
    id: 'box_generator',
    zone: 'generator',
    x: 0.0,
    z: 0.95,
    rotationY: Math.PI,
  },
];

const POWER_SWITCH: PowerSwitchDef = {
  zone: 'generator',
  x: 6.5,
  y: 1.35,
  z: -23.4,
  rotationY: 0,
};

const PACK_A_PUNCH: PackAPunchDef = {
  zone: 'generator',
  x: 0.0,
  z: -22.85,
  rotationY: 0,
  cost: 5000,
};

const LIGHTS: LightDef[] = [
  // Courtyard: two flickering burning oil drums + moonlit skylight spill
  {
    x: -2.8,
    y: 1.4,
    z: 8.2,
    color: 0xff7a22,
    intensity: 28,
    distance: 19,
    zone: 'courtyard',
    mode: 'fire',
  },
  {
    x: 3.2,
    y: 1.4,
    z: 17.8,
    color: 0xff741e,
    intensity: 26,
    distance: 19,
    zone: 'courtyard',
    mode: 'fire',
  },
  {
    x: 0.0,
    y: 4.1,
    z: 12.0,
    color: 0x8bb8ff,
    intensity: 16,
    distance: 24,
    zone: 'courtyard',
    mode: 'always',
  },
  // Armory: red emergency light before power + twin overhead fluorescents after power
  {
    x: -19.0,
    y: 4.0,
    z: 4.0,
    color: 0xff2f22,
    intensity: 18,
    distance: 22,
    zone: 'armory',
    mode: 'power_off',
  },
  {
    x: -19.0,
    y: 4.2,
    z: -3.5,
    color: 0xd8eeff,
    intensity: 26,
    distance: 22,
    zone: 'armory',
    mode: 'power_on',
  },
  {
    x: -19.0,
    y: 4.2,
    z: 11.5,
    color: 0xd8eeff,
    intensity: 26,
    distance: 22,
    zone: 'armory',
    mode: 'power_on',
  },
  // Corridor: red emergency light before power + twin overhead fluorescents after power
  {
    x: 19.0,
    y: 4.0,
    z: 4.0,
    color: 0xff2f22,
    intensity: 18,
    distance: 22,
    zone: 'corridor',
    mode: 'power_off',
  },
  {
    x: 19.0,
    y: 4.2,
    z: -3.5,
    color: 0xd8eeff,
    intensity: 26,
    distance: 22,
    zone: 'corridor',
    mode: 'power_on',
  },
  {
    x: 19.0,
    y: 4.2,
    z: 11.5,
    color: 0xd8eeff,
    intensity: 26,
    distance: 22,
    zone: 'corridor',
    mode: 'power_on',
  },
  // Generator Hall: emergency red before power + Tesla cyan core + North plaza industrial light
  {
    x: 0.0,
    y: 4.0,
    z: -4.2,
    color: 0xff2a20,
    intensity: 22,
    distance: 24,
    zone: 'generator',
    mode: 'power_off',
  },
  {
    x: 0.0,
    y: 2.8,
    z: -10.0,
    color: 0x3fd4ff,
    intensity: 34,
    distance: 26,
    zone: 'generator',
    mode: 'power_on',
  },
  {
    x: 0.0,
    y: 4.2,
    z: -18.5,
    color: 0xdceeff,
    intensity: 28,
    distance: 24,
    zone: 'generator',
    mode: 'power_on',
  },
];

const HELLHOUND_SPAWNS: Array<{ zone: ZoneId; x: number; z: number }> = [
  // Courtyard
  { zone: 'courtyard', x: -8.5, z: 14.0 },
  { zone: 'courtyard', x: 8.5, z: 14.0 },
  { zone: 'courtyard', x: -8.5, z: 18.5 },
  { zone: 'courtyard', x: 8.5, z: 18.5 },
  { zone: 'courtyard', x: 0.0, z: 5.0 },
  // Armory
  { zone: 'armory', x: -22.5, z: -6.0 },
  { zone: 'armory', x: -15.5, z: -2.0 },
  { zone: 'armory', x: -22.5, z: 5.0 },
  { zone: 'armory', x: -15.5, z: 13.0 },
  // Corridor
  { zone: 'corridor', x: 22.5, z: -6.0 },
  { zone: 'corridor', x: 15.5, z: -2.0 },
  { zone: 'corridor', x: 22.5, z: 5.0 },
  { zone: 'corridor', x: 15.5, z: 13.0 },
  // Generator Hall
  { zone: 'generator', x: -8.0, z: -14.0 },
  { zone: 'generator', x: 8.0, z: -14.0 },
  { zone: 'generator', x: -8.0, z: -3.5 },
  { zone: 'generator', x: 8.0, z: -3.5 },
  { zone: 'generator', x: 0.0, z: -18.0 },
];

export const MAP_DATA: MapDefinition = {
  name: 'DEAD SECTOR // BUNKER 04',
  gridMinX: -32,
  gridMaxX: 32,
  gridMinZ: -30,
  gridMaxZ: 30,
  cellSize: 0.8,
  playerSpawn: { x: 0, y: 0, z: 12 },
  playerSpawnYaw: 0,
  zones: ZONES,
  walls: WALLS,
  doors: DOORS,
  barriers: BARRIERS,
  wallBuys: WALL_BUYS,
  perkMachines: PERK_MACHINES,
  mysteryBoxPads: MYSTERY_BOX_PADS,
  powerSwitch: POWER_SWITCH,
  packAPunch: PACK_A_PUNCH,
  lights: LIGHTS,
  hellhoundSpawns: HELLHOUND_SPAWNS,
};

export function getZoneAt(x: number, z: number): ZoneId {
  if (x < -12) return 'armory';
  if (x > 12) return 'corridor';
  if (z < 2) return 'generator';
  return 'courtyard';
}

export function getZoneDisplayName(zone: ZoneId): string {
  return ZONE_NAMES[zone] ?? 'Unknown Sector';
}
