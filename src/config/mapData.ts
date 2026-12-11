import type {
  AmmoCacheDef,
  ArmorBenchDef,
  BarrierWindowDef,
  CorridorTrapDef,
  DoorDef,
  LightDef,
  MapDefinition,
  MysteryBoxPadDef,
  OverrideRelayDef,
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
const VENT_H = 1.45; // Crouch / Slide maintenance vent clearance (blocks standing 1.85m & upright zombies 1.78m)
const VENT_HDR_H = H - VENT_H; // 3.15m header above vent
const VENT_HDR_Y = VENT_H + VENT_HDR_H / 2; // 3.025m center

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
  {
    id: 'reactor_yard',
    displayName: 'North Reactor Yard',
    minX: -18,
    maxX: 18,
    minZ: -46,
    maxZ: -24,
  },
  {
    id: 'containment_lab',
    displayName: 'Containment Lab',
    minX: -40,
    maxX: -26,
    minZ: -10,
    maxZ: 18,
  },
];

const ZONE_NAMES: Record<ZoneId, string> = {
  courtyard: 'Spawn Courtyard',
  armory: 'West Armory',
  corridor: 'East Mess Hall',
  generator: 'Generator Hall',
  reactor_yard: 'North Reactor Yard',
  containment_lab: 'Containment Lab',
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
  // =========================================================================
  wallX('div_courtyard_generator', -11.7, 11.7, 2, 'courtyard', 'concrete'),

  // =========================================================================
  // 2. COURTYARD SOUTH OUTER WALL (Z = 22, X: [-12.3, 12.3])
  // Cutouts: barrier_courtyard_sw (X: [-7.1, -4.9]), barrier_courtyard_se (X: [4.9, 7.1])
  // =========================================================================
  wallX('ct_south_w', -12.3, -7.1, 22, 'courtyard', 'brick'),
  wallX('ct_south_sw_sill', -7.1, -4.9, 22, 'courtyard', 'concrete', SILL_H, SILL_H / 2),
  wallX('ct_south_sw_hdr', -7.1, -4.9, 22, 'courtyard', 'brick', HEADER_H, HEADER_Y),
  wallX('ct_south_mid', -4.9, 4.9, 22, 'courtyard', 'brick'),
  wallX('ct_south_se_sill', 4.9, 7.1, 22, 'courtyard', 'concrete', SILL_H, SILL_H / 2),
  wallX('ct_south_se_hdr', 4.9, 7.1, 22, 'courtyard', 'brick', HEADER_H, HEADER_Y),
  wallX('ct_south_e', 7.1, 12.3, 22, 'courtyard', 'brick'),

  // =========================================================================
  // 3. GENERATOR HALL <-> NORTH REACTOR YARD WALL (Z = -24, X: [-18.3, 18.3])
  // Cutouts:
  //   - Crouch Vent B:          X: [-11.0, -9.2] (clearance 1.45m, metal header above)
  //   - door_generator_reactor: X: [5.5, 9.5]    (4.0m blast door, lintel above y=3.6)
  // =========================================================================
  wallX('ry_south_wing_w', -18.3, -11.0, -24, 'reactor_yard', 'concrete'),
  wallX('gen_n_vent_hdr', -11.0, -9.2, -24, 'generator', 'metal', VENT_HDR_H, VENT_HDR_Y),
  wallX('gen_n_mid', -9.2, 5.5, -24, 'generator', 'concrete'),
  wallX('gen_n_door_hdr', 5.5, 9.5, -24, 'generator', 'metal', DOOR_LINTEL_H, DOOR_LINTEL_Y),
  wallX('ry_south_wing_e', 9.5, 18.3, -24, 'reactor_yard', 'concrete'),

  // =========================================================================
  // 4. LONGITUDINAL WEST SPINE WALL (X = -12, Z: [-23.7, 21.7])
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
  // Armory North wall has barrier_armory_n at X: [-16.6, -14.4]
  // Armory South wall has barrier_armory_s at X: [-23.6, -21.4]
  // Armory West wall (X = -26) separates Armory from Containment Lab:
  //   - door_armory_lab: Z: [1.0, 5.0]    (4.0m blast door)
  //   - Crouch Vent A:   Z: [13.5, 15.3]  (1.8m wide x 1.45m clearance)
  // =========================================================================
  wallX('arm_north_w', -26.3, -16.6, -10, 'armory', 'concrete'),
  wallX('arm_north_win_sill', -16.6, -14.4, -10, 'armory', 'concrete', SILL_H, SILL_H / 2),
  wallX('arm_north_win_hdr', -16.6, -14.4, -10, 'armory', 'brick', HEADER_H, HEADER_Y),
  wallX('arm_north_e', -14.4, -12.3, -10, 'armory', 'concrete'),

  wallX('arm_south_w', -26.3, -23.6, 18, 'armory', 'concrete'),
  wallX('arm_south_win_sill', -23.6, -21.4, 18, 'armory', 'concrete', SILL_H, SILL_H / 2),
  wallX('arm_south_win_hdr', -23.6, -21.4, 18, 'armory', 'brick', HEADER_H, HEADER_Y),
  wallX('arm_south_e', -21.4, -12.3, 18, 'armory', 'concrete'),

  wallZ('arm_west_n', -9.7, 1.0, -26, 'armory', 'concrete'),
  wallZ('arm_west_door_hdr', 1.0, 5.0, -26, 'armory', 'metal', DOOR_LINTEL_H, DOOR_LINTEL_Y),
  wallZ('arm_west_mid', 5.0, 13.5, -26, 'armory', 'concrete'),
  wallZ('arm_west_vent_hdr', 13.5, 15.3, -26, 'armory', 'metal', VENT_HDR_H, VENT_HDR_Y),
  wallZ('arm_west_s', 15.3, 17.7, -26, 'armory', 'concrete'),

  // =========================================================================
  // 7. EAST MESS HALL / CORRIDOR PERIMETER WALLS (X: [12, 26], Z: [-10, 18])
  // =========================================================================
  wallX('cor_north_wall', 12.3, 26.3, -10, 'corridor', 'concrete'),
  wallX('cor_south_wall', 12.3, 26.3, 18, 'corridor', 'concrete'),
  wallZ('cor_east_n', -9.7, -4.1, 26, 'corridor', 'brick'),
  wallZ('cor_east_n_sill', -4.1, -1.9, 26, 'corridor', 'concrete', SILL_H, SILL_H / 2),
  wallZ('cor_east_n_hdr', -4.1, -1.9, 26, 'corridor', 'brick', HEADER_H, HEADER_Y),
  wallZ('cor_east_mid', -1.9, 9.9, 26, 'corridor', 'concrete'),
  wallZ('cor_east_s_sill', 9.9, 12.1, 26, 'corridor', 'concrete', SILL_H, SILL_H / 2),
  wallZ('cor_east_s_hdr', 9.9, 12.1, 26, 'corridor', 'brick', HEADER_H, HEADER_Y),
  wallZ('cor_east_s', 12.1, 17.7, 26, 'corridor', 'brick'),

  // =========================================================================
  // 8. NORTH REACTOR YARD PERIMETER WALLS (X: [-18, 18], Z: [-46, -24])
  // Open-sky moonlit high-round arena with 2 North barriers (X=-8, X=+8)
  // =========================================================================
  wallX('ry_north_w', -18.3, -9.1, -46, 'reactor_yard', 'concrete'),
  wallX('ry_north_nw_sill', -9.1, -6.9, -46, 'reactor_yard', 'concrete', SILL_H, SILL_H / 2),
  wallX('ry_north_nw_hdr', -9.1, -6.9, -46, 'reactor_yard', 'concrete', HEADER_H, HEADER_Y),
  wallX('ry_north_mid', -6.9, 6.9, -46, 'reactor_yard', 'concrete'),
  wallX('ry_north_ne_sill', 6.9, 9.1, -46, 'reactor_yard', 'concrete', SILL_H, SILL_H / 2),
  wallX('ry_north_ne_hdr', 6.9, 9.1, -46, 'reactor_yard', 'concrete', HEADER_H, HEADER_Y),
  wallX('ry_north_e', 9.1, 18.3, -46, 'reactor_yard', 'concrete'),
  wallZ('ry_west_wall', -45.7, -24.3, -18, 'reactor_yard', 'concrete'),
  wallZ('ry_east_wall', -45.7, -24.3, 18, 'reactor_yard', 'concrete'),

  // =========================================================================
  // 9. SUB-LEVEL CONTAINMENT LAB PERIMETER WALLS (X: [-40, -26], Z: [-10, 18])
  // West outer wall (X = -40) has 2 barriers at Z = -3 and Z = 11
  // =========================================================================
  wallX('lab_north_wall', -40.3, -26.3, -10, 'containment_lab', 'lab_tile'),
  wallX('lab_south_wall', -40.3, -26.3, 18, 'containment_lab', 'lab_tile'),
  wallZ('lab_west_n', -9.7, -4.1, -40, 'containment_lab', 'lab_tile'),
  wallZ('lab_west_n_sill', -4.1, -1.9, -40, 'containment_lab', 'concrete', SILL_H, SILL_H / 2),
  wallZ('lab_west_n_hdr', -4.1, -1.9, -40, 'containment_lab', 'lab_tile', HEADER_H, HEADER_Y),
  wallZ('lab_west_mid', -1.9, 9.9, -40, 'containment_lab', 'lab_tile'),
  wallZ('lab_west_s_sill', 9.9, 12.1, -40, 'containment_lab', 'concrete', SILL_H, SILL_H / 2),
  wallZ('lab_west_s_hdr', 9.9, 12.1, -40, 'containment_lab', 'lab_tile', HEADER_H, HEADER_Y),
  wallZ('lab_west_s', 12.1, 17.7, -40, 'containment_lab', 'lab_tile'),

  // =========================================================================
  // 10. INTERIOR PILLARS, COVER, CRATES & SANDBAGS
  // =========================================================================

  // --- Courtyard ---
  { id: 'ct_pillar_nw', x: -6.2, y: H / 2, z: 6.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_pillar_ne', x: 6.2, y: H / 2, z: 6.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_pillar_sw', x: -6.2, y: H / 2, z: 17.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_pillar_se', x: 6.2, y: H / 2, z: 17.2, w: 1.0, h: H, d: 1.0, material: 'pillar', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_rubble_sw', x: -2.4, y: 0.48, z: 16.0, w: 2.0, h: 0.96, d: 0.75, material: 'concrete', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_rubble_se', x: 4.0, y: 0.48, z: 13.8, w: 2.0, h: 0.96, d: 0.75, material: 'sandbag', zone: 'courtyard', blocksBullets: true },
  { id: 'ct_crate_ne', x: 9.8, y: 0.55, z: 4.0, w: 1.4, h: 1.1, d: 1.2, material: 'crate', zone: 'courtyard', blocksBullets: true },

  // --- West Armory ---
  { id: 'arm_pillar_n', x: -19.0, y: H / 2, z: -1.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'armory', blocksBullets: true },
  { id: 'arm_pillar_s', x: -19.0, y: H / 2, z: 9.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'armory', blocksBullets: true },
  { id: 'arm_crate_nw', x: -23.6, y: 0.55, z: -8.3, w: 1.6, h: 1.1, d: 1.2, material: 'crate', zone: 'armory', blocksBullets: true },

  // --- East Mess Hall / Corridor ---
  { id: 'cor_pillar_n', x: 19.0, y: H / 2, z: -1.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'corridor', blocksBullets: true },
  { id: 'cor_pillar_s', x: 19.0, y: H / 2, z: 9.0, w: 1.4, h: H, d: 1.4, material: 'pillar', zone: 'corridor', blocksBullets: true },
  { id: 'cor_sandbag_mid', x: 19.0, y: 0.52, z: 4.0, w: 1.2, h: 1.04, d: 3.4, material: 'sandbag', zone: 'corridor', blocksBullets: true },
  { id: 'cor_sandbag_se', x: 23.4, y: 0.5, z: 15.9, w: 2.2, h: 1.0, d: 0.95, material: 'sandbag', zone: 'corridor', blocksBullets: true },
  { id: 'cor_crate_ne', x: 23.6, y: 0.55, z: -8.3, w: 1.5, h: 1.1, d: 1.2, material: 'crate', zone: 'corridor', blocksBullets: true },

  // --- Generator Hall ---
  { id: 'gen_tesla_core', x: 0.0, y: H / 2, z: -10.0, w: 3.2, h: H, d: 3.2, material: 'metal', zone: 'generator', blocksBullets: true },
  { id: 'gen_pap_buttress_w', x: -3.4, y: H / 2, z: -22.8, w: 0.8, h: H, d: 1.8, material: 'pillar', zone: 'generator', blocksBullets: true },
  { id: 'gen_pap_buttress_e', x: 3.4, y: H / 2, z: -22.8, w: 0.8, h: H, d: 1.8, material: 'pillar', zone: 'generator', blocksBullets: true },
  { id: 'gen_transformer_w', x: -6.8, y: 0.75, z: 0.95, w: 2.2, h: 1.5, d: 1.1, material: 'metal', zone: 'generator', blocksBullets: true },
  { id: 'gen_transformer_e', x: 6.8, y: 0.75, z: 0.95, w: 2.2, h: 1.5, d: 1.1, material: 'metal', zone: 'generator', blocksBullets: true },

  // --- North Reactor Yard: Crashed Helicopter Centerpiece + Low Cover Sandbags ---
  { id: 'ry_heli_hull', x: 0.0, y: 1.25, z: -35.5, w: 6.2, h: 2.5, d: 2.8, material: 'metal', zone: 'reactor_yard', blocksBullets: true },
  { id: 'ry_sandbag_w', x: -11.5, y: 0.52, z: -31.0, w: 2.6, h: 1.04, d: 0.9, material: 'sandbag', zone: 'reactor_yard', blocksBullets: true },
  { id: 'ry_sandbag_e', x: 11.5, y: 0.52, z: -39.5, w: 2.6, h: 1.04, d: 0.9, material: 'sandbag', zone: 'reactor_yard', blocksBullets: true },
  { id: 'ry_crate_nw', x: -15.4, y: 0.6, z: -43.2, w: 1.8, h: 1.2, d: 1.4, material: 'crate', zone: 'reactor_yard', blocksBullets: true },

  // --- Containment Lab: Twin Element-115 Specimen Vats + Lab Consoles ---
  { id: 'lab_vat_n', x: -33.0, y: H / 2, z: -1.5, w: 1.6, h: H, d: 1.6, material: 'metal', zone: 'containment_lab', blocksBullets: true },
  { id: 'lab_vat_s', x: -33.0, y: H / 2, z: 9.5, w: 1.6, h: H, d: 1.6, material: 'metal', zone: 'containment_lab', blocksBullets: true },
  { id: 'lab_console_ne', x: -28.0, y: 0.55, z: -4.2, w: 1.4, h: 1.1, d: 2.0, material: 'metal', zone: 'containment_lab', blocksBullets: true },
  { id: 'lab_crate_sw', x: -37.8, y: 0.55, z: 16.0, w: 1.8, h: 1.1, d: 1.2, material: 'crate', zone: 'containment_lab', blocksBullets: true },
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
  {
    id: 'door_generator_reactor',
    name: 'Reactor Yard Bulkhead',
    x: 7.5,
    y: DOOR_H / 2,
    z: -24,
    w: 4.0,
    h: DOOR_H,
    d: 0.55,
    cost: 1500,
    connects: ['generator', 'reactor_yard'],
    orientation: 'x',
  },
  {
    id: 'door_armory_lab',
    name: 'Containment Lab Airlock',
    x: -26,
    y: DOOR_H / 2,
    z: 3.0,
    w: 0.55,
    h: DOOR_H,
    d: 4.0,
    cost: 1250,
    connects: ['armory', 'containment_lab'],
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
  // Courtyard (4 windows)
  makeBarrier('barrier_courtyard_sw', 'courtyard', -6, 22, 0, -1),
  makeBarrier('barrier_courtyard_se', 'courtyard', 6, 22, 0, -1),
  makeBarrier('barrier_courtyard_w', 'courtyard', -12, 20, 1, 0),
  makeBarrier('barrier_courtyard_e', 'courtyard', 12, 20, -1, 0),
  // Armory (2 exterior windows: North & South walls)
  makeBarrier('barrier_armory_n', 'armory', -15.5, -10, 0, 1),
  makeBarrier('barrier_armory_s', 'armory', -22.5, 18, 0, -1),
  // Corridor (2 windows on East exterior wall)
  makeBarrier('barrier_corridor_n', 'corridor', 26, -3, -1, 0),
  makeBarrier('barrier_corridor_s', 'corridor', 26, 11, -1, 0),
  // Generator Hall (2 windows on West & East flanks)
  makeBarrier('barrier_generator_w', 'generator', -12, -17, 1, 0),
  makeBarrier('barrier_generator_e', 'generator', 12, -17, -1, 0),
  // North Reactor Yard (2 windows on North outer wall)
  makeBarrier('barrier_reactor_nw', 'reactor_yard', -8, -46, 0, 1),
  makeBarrier('barrier_reactor_ne', 'reactor_yard', 8, -46, 0, 1),
  // Containment Lab (2 windows on West outer wall)
  makeBarrier('barrier_lab_n', 'containment_lab', -40, -3, 1, 0),
  makeBarrier('barrier_lab_s', 'containment_lab', -40, 11, 1, 0),
];

const WALL_BUYS: WallBuyDef[] = [
  // Courtyard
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
    z: -3.5,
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
  // North Reactor Yard
  {
    id: 'wb_ppsh41',
    weaponId: 'ppsh41',
    cost: 1800,
    zone: 'reactor_yard',
    x: 17.67,
    y: 1.55,
    z: -35.0,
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
    x: -19.5,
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
    x: -6.4,
    z: -23.15,
    rotationY: 0,
  },
  {
    id: 'phd_slider',
    zone: 'reactor_yard',
    x: -17.15,
    z: -35.0,
    rotationY: Math.PI / 2,
  },
  {
    id: 'deadshot',
    zone: 'containment_lab',
    x: -33.0,
    z: -9.15,
    rotationY: 0,
  },
  {
    id: 'mule_kick',
    zone: 'containment_lab',
    x: -33.0,
    z: 17.15,
    rotationY: Math.PI,
  },
];

const MYSTERY_BOX_PADS: MysteryBoxPadDef[] = [
  {
    id: 'box_armory',
    zone: 'armory',
    x: -17.0,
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
  {
    id: 'box_reactor',
    zone: 'reactor_yard',
    x: 0.0,
    z: -44.85,
    rotationY: 0,
  },
];

const POWER_SWITCH: PowerSwitchDef = {
  zone: 'generator',
  x: 11.4,
  y: 1.35,
  z: -12.0,
  rotationY: -Math.PI / 2,
};

const PACK_A_PUNCH: PackAPunchDef = {
  zone: 'generator',
  x: 0.0,
  z: -22.85,
  rotationY: 0,
  cost: 5000,
};

const ARMOR_BENCHES: ArmorBenchDef[] = [
  {
    id: 'bench_courtyard',
    zone: 'courtyard',
    x: 11.0,
    z: 15.5,
    rotationY: -Math.PI / 2,
  },
  {
    id: 'bench_lab',
    zone: 'containment_lab',
    x: -39.0,
    z: 4.0,
    rotationY: Math.PI / 2,
  },
];

const AMMO_CACHES: AmmoCacheDef[] = [
  {
    id: 'ammo_reactor',
    zone: 'reactor_yard',
    x: 14.0,
    z: -25.15,
    rotationY: Math.PI,
  },
  {
    id: 'ammo_lab',
    zone: 'containment_lab',
    x: -27.5,
    z: -8.8,
    rotationY: 0,
  },
];

const OVERRIDE_RELAYS: OverrideRelayDef[] = [
  {
    id: 'relay_armory',
    name: 'West Armory Relay Alpha',
    zone: 'armory',
    x: -19.0,
    z: 4.0,
    chargeDuration: 10.0,
  },
  {
    id: 'relay_corridor',
    name: 'East Mess Relay Beta',
    zone: 'corridor',
    x: 22.2,
    z: 4.0,
    chargeDuration: 10.0,
  },
  {
    id: 'relay_lab',
    name: 'Containment Lab Relay Gamma',
    zone: 'containment_lab',
    x: -33.0,
    z: 4.0,
    chargeDuration: 10.0,
  },
];

const CORRIDOR_TRAPS: CorridorTrapDef[] = [
  {
    id: 'trap_west_spine',
    name: 'West Armory Arc-Trap',
    zone: 'courtyard',
    switchX: -10.8,
    switchZ: 12.6,
    minX: -13.6,
    maxX: -10.4,
    minZ: 8.0,
    maxZ: 12.0,
    cost: 1000,
    duration: 14.0,
    cooldown: 35.0,
  },
  {
    id: 'trap_east_spine',
    name: 'East Mess Plasma-Trap',
    zone: 'courtyard',
    switchX: 10.8,
    switchZ: 12.6,
    minX: 10.4,
    maxX: 13.6,
    minZ: 8.0,
    maxZ: 12.0,
    cost: 1000,
    duration: 14.0,
    cooldown: 35.0,
  },
];

const LIGHTS: LightDef[] = [
  // Courtyard
  { x: -2.8, y: 1.4, z: 8.2, color: 0xff7a22, intensity: 28, distance: 19, zone: 'courtyard', mode: 'fire' },
  { x: 3.2, y: 1.4, z: 17.8, color: 0xff741e, intensity: 26, distance: 19, zone: 'courtyard', mode: 'fire' },
  { x: 0.0, y: 4.1, z: 12.0, color: 0x8bb8ff, intensity: 16, distance: 24, zone: 'courtyard', mode: 'always' },
  // Armory
  { x: -19.0, y: 4.0, z: 4.0, color: 0xff2f22, intensity: 18, distance: 22, zone: 'armory', mode: 'power_off' },
  { x: -19.0, y: 4.2, z: -3.5, color: 0xd8eeff, intensity: 26, distance: 22, zone: 'armory', mode: 'power_on' },
  { x: -19.0, y: 4.2, z: 11.5, color: 0xd8eeff, intensity: 26, distance: 22, zone: 'armory', mode: 'power_on' },
  // Corridor
  { x: 19.0, y: 4.0, z: 4.0, color: 0xff2f22, intensity: 18, distance: 22, zone: 'corridor', mode: 'power_off' },
  { x: 19.0, y: 4.2, z: -3.5, color: 0xd8eeff, intensity: 26, distance: 22, zone: 'corridor', mode: 'power_on' },
  { x: 19.0, y: 4.2, z: 11.5, color: 0xd8eeff, intensity: 26, distance: 22, zone: 'corridor', mode: 'power_on' },
  // Generator Hall
  { x: 0.0, y: 4.0, z: -4.2, color: 0xff2a20, intensity: 22, distance: 24, zone: 'generator', mode: 'power_off' },
  { x: 0.0, y: 2.8, z: -10.0, color: 0x3fd4ff, intensity: 34, distance: 26, zone: 'generator', mode: 'power_on' },
  { x: 0.0, y: 4.2, z: -18.5, color: 0xdceeff, intensity: 28, distance: 24, zone: 'generator', mode: 'power_on' },
  // North Reactor Yard (moonlit open arena + crashed chopper fire)
  { x: 0.0, y: 2.2, z: -35.5, color: 0xff7b29, intensity: 30, distance: 26, zone: 'reactor_yard', mode: 'fire' },
  { x: -12.0, y: 4.4, z: -35.0, color: 0x8bb8ff, intensity: 22, distance: 28, zone: 'reactor_yard', mode: 'always' },
  { x: 12.0, y: 4.4, z: -35.0, color: 0xd8eeff, intensity: 26, distance: 28, zone: 'reactor_yard', mode: 'power_on' },
  // Containment Lab (Element-115 sickly cyan/emerald bio-glow)
  { x: -33.0, y: 3.6, z: 4.0, color: 0xff2a20, intensity: 18, distance: 22, zone: 'containment_lab', mode: 'power_off' },
  { x: -33.0, y: 3.8, z: -1.5, color: 0x22d3ee, intensity: 28, distance: 22, zone: 'containment_lab', mode: 'power_on' },
  { x: -33.0, y: 3.8, z: 9.5, color: 0x34d399, intensity: 26, distance: 22, zone: 'containment_lab', mode: 'power_on' },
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
  // North Reactor Yard
  { zone: 'reactor_yard', x: -12.0, z: -28.0 },
  { zone: 'reactor_yard', x: 12.0, z: -28.0 },
  { zone: 'reactor_yard', x: -12.0, z: -41.0 },
  { zone: 'reactor_yard', x: 12.0, z: -41.0 },
  { zone: 'reactor_yard', x: 0.0, z: -28.5 },
  // Containment Lab
  { zone: 'containment_lab', x: -36.5, z: -5.5 },
  { zone: 'containment_lab', x: -29.5, z: 4.0 },
  { zone: 'containment_lab', x: -36.5, z: 13.5 },
  { zone: 'containment_lab', x: -29.5, z: 13.5 },
];

export const MAP_DATA: MapDefinition = {
  name: 'BUNKER 04',
  gridMinX: -46,
  gridMaxX: 32,
  gridMinZ: -52,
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
  armorBenches: ARMOR_BENCHES,
  ammoCaches: AMMO_CACHES,
  overrideRelays: OVERRIDE_RELAYS,
  corridorTraps: CORRIDOR_TRAPS,
  lights: LIGHTS,
  hellhoundSpawns: HELLHOUND_SPAWNS,
};

export function getZoneAt(x: number, z: number): ZoneId {
  if (z < -24) return 'reactor_yard';
  if (x < -26) return 'containment_lab';
  if (x < -12) return 'armory';
  if (x > 12) return 'corridor';
  if (z < 2) return 'generator';
  return 'courtyard';
}

export function getZoneDisplayName(zone: ZoneId): string {
  return ZONE_NAMES[zone] ?? 'Unknown Sector';
}
