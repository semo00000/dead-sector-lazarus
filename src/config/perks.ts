import type { PerkId, PerkSpec } from '../types';

export const PERKS: Record<PerkId, PerkSpec> = {
  quick_revive: {
    id: 'quick_revive',
    name: 'Quick Revive',
    shortLabel: 'QR',
    description: 'Automatically revives you when downed in solo (max 3 uses).',
    cost: 500,
    requiresPower: false,
    colorHex: '#38bdf8',
    emissiveColor: 0x38bdf8,
    maxUsesSolo: 3,
  },

  juggernog: {
    id: 'juggernog',
    name: 'Juggernog',
    shortLabel: 'JUG',
    description: 'Greatly increases maximum health (100 → 250 HP).',
    cost: 2500,
    requiresPower: true,
    colorHex: '#ef4444',
    emissiveColor: 0xef4444,
  },

  speed_cola: {
    id: 'speed_cola',
    name: 'Speed Cola',
    shortLabel: 'SPD',
    description: 'Doubles weapon reload speed and barrier repair speed.',
    cost: 3000,
    requiresPower: true,
    colorHex: '#22c55e',
    emissiveColor: 0x22c55e,
  },

  double_tap: {
    id: 'double_tap',
    name: 'Double Tap II',
    shortLabel: 'DT2',
    description: '+33% fire rate and fires 2 rounds for every bullet spent.',
    cost: 2000,
    requiresPower: true,
    colorHex: '#f59e0b',
    emissiveColor: 0xf59e0b,
  },

  stamin_up: {
    id: 'stamin_up',
    name: 'Stamin-Up',
    shortLabel: 'STM',
    description: '+18% movement speed and double sprint stamina capacity.',
    cost: 2000,
    requiresPower: true,
    colorHex: '#eab308',
    emissiveColor: 0xeab308,
  },
};

export const PERK_LIST: PerkSpec[] = [
  PERKS.quick_revive,
  PERKS.juggernog,
  PERKS.speed_cola,
  PERKS.double_tap,
  PERKS.stamin_up,
];
