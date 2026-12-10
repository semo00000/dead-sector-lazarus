import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { PerkId, WeaponId } from '../types';

export type PropModelId =
  | 'zombie'
  | 'hellhound'
  | 'brute'
  | 'panzer_soldat'
  | 'tesla_abomination'
  | 'pack_a_punch'
  | 'mystery_box'
  | 'perk_machine'
  | 'teddy_bear'
  | 'tesla_core'
  | 'armor_bench'
  | 'ammo_crate'
  | 'monkey_bomb'
  | 'crashed_heli';

export type WeaponModelId = WeaponId | 'knife';

export interface LoadedAssets {
  textures: {
    concrete?: THREE.Texture;
    brick?: THREE.Texture;
    floor?: THREE.Texture;
    metal?: THREE.Texture;
    wood?: THREE.Texture;
    crate?: THREE.Texture;
    sandbag?: THREE.Texture;
    papCamo?: THREE.Texture;
    mysteryBoxWood?: THREE.Texture;
    zombieSkin?: THREE.Texture;
    zombieCoat?: THREE.Texture;
    papFaceplate?: THREE.Texture;
    bossPanzerArmor?: THREE.Texture;
    labTile?: THREE.Texture;
    helipadAsphalt?: THREE.Texture;
    perks: Partial<Record<PerkId, THREE.Texture>>;
  };
  props: Partial<Record<PropModelId, THREE.Group>>;
  weapons: Partial<Record<WeaponModelId, THREE.Group>>;
  ready: boolean;
}

const TEXTURE_MANIFEST: Array<{
  key: keyof Omit<LoadedAssets['textures'], 'perks'>;
  url: string;
  repeat: boolean;
}> = [
  { key: 'concrete', url: './assets/textures/bunker_concrete.jpg', repeat: true },
  { key: 'brick', url: './assets/textures/bunker_brick.jpg', repeat: true },
  { key: 'floor', url: './assets/textures/bunker_floor.jpg', repeat: true },
  { key: 'metal', url: './assets/textures/rusted_metal.jpg', repeat: true },
  { key: 'wood', url: './assets/textures/wood_planks.jpg', repeat: true },
  { key: 'crate', url: './assets/textures/crate_wood.jpg', repeat: false },
  { key: 'sandbag', url: './assets/textures/sandbag.jpg', repeat: true },
  { key: 'papCamo', url: './assets/textures/pap_camo.jpg', repeat: true },
  { key: 'mysteryBoxWood', url: './assets/textures/mystery_box_wood.jpg', repeat: true },
  { key: 'zombieSkin', url: './assets/textures/zombie_skin.jpg', repeat: true },
  { key: 'zombieCoat', url: './assets/textures/zombie_coat.jpg', repeat: true },
  { key: 'papFaceplate', url: './assets/textures/pap_faceplate.jpg', repeat: false },
  { key: 'bossPanzerArmor', url: './assets/textures/boss_panzer_armor.jpg', repeat: true },
  { key: 'labTile', url: './assets/textures/lab_tile_tex.jpg', repeat: true },
  { key: 'helipadAsphalt', url: './assets/textures/helipad_asphalt.jpg', repeat: true },
];

const PERK_TEXTURE_MANIFEST: Array<{ id: PerkId; url: string }> = [
  { id: 'juggernog', url: './assets/textures/perk_juggernog.jpg' },
  { id: 'speed_cola', url: './assets/textures/perk_speed_cola.jpg' },
  { id: 'double_tap', url: './assets/textures/perk_double_tap.jpg' },
  { id: 'quick_revive', url: './assets/textures/perk_quick_revive.jpg' },
  { id: 'stamin_up', url: './assets/textures/perk_stamin_up.jpg' },
  { id: 'phd_slider', url: './assets/textures/perk_phd_slider.jpg' },
  { id: 'deadshot', url: './assets/textures/perk_deadshot.jpg' },
  { id: 'mule_kick', url: './assets/textures/perk_mule_kick.jpg' },
];

const PROP_MODEL_MANIFEST: PropModelId[] = [
  'zombie',
  'hellhound',
  'brute',
  'panzer_soldat',
  'tesla_abomination',
  'pack_a_punch',
  'mystery_box',
  'perk_machine',
  'teddy_bear',
  'tesla_core',
  'armor_bench',
  'ammo_crate',
  'monkey_bomb',
  'crashed_heli',
];

const WEAPON_MODEL_MANIFEST: WeaponModelId[] = [
  'm1911',
  'm14',
  'olympia',
  'mp40',
  'stakeout',
  'ak74u',
  'stg44',
  'rpk',
  'galil',
  'l96a1',
  'ppsh41',
  'mg42',
  'raygun',
  'raygun_mk2',
  'thundergun',
  'wunderwaffe',
  'knife',
];

/**
 * Deep-clones a cached GLB Group and isolates all mesh materials so per-instance
 * effects (hit flashes, Pack-a-Punch camo swaps, perk posters) never mutate the template.
 */
export function cloneModelWithUniqueMaterials(template: THREE.Group): THREE.Group {
  const clone = template.clone(true);
  clone.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      if (Array.isArray(mesh.material)) {
        mesh.material = mesh.material.map((m) => m.clone());
      } else if (mesh.material) {
        mesh.material = mesh.material.clone();
      }
    }
  });
  return clone;
}

/**
 * Asynchronously loads all Nano Banana textures and Blender .glb 3D models.
 * Any single asset failure logs a warning and degrades gracefully to procedural fallbacks.
 */
export async function loadGameAssets(
  onProgress?: (loaded: number, total: number, label: string) => void
): Promise<LoadedAssets> {
  const result: LoadedAssets = {
    textures: { perks: {} },
    props: {},
    weapons: {},
    ready: false,
  };

  if (typeof window === 'undefined' || typeof fetch === 'undefined') {
    result.ready = true;
    return result;
  }

  const texLoader = new THREE.TextureLoader();
  const gltfLoader = new GLTFLoader();

  const total =
    TEXTURE_MANIFEST.length +
    PERK_TEXTURE_MANIFEST.length +
    PROP_MODEL_MANIFEST.length +
    WEAPON_MODEL_MANIFEST.length;
  let loaded = 0;

  const bump = (label: string) => {
    loaded++;
    onProgress?.(loaded, total, label);
  };

  const embedded: Record<string, string> | undefined = (
    window as unknown as { __EMBEDDED_ASSETS__?: Record<string, string> }
  ).__EMBEDDED_ASSETS__;

  const base64ToArrayBuffer = (b64: string): ArrayBuffer => {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return bytes.buffer;
  };

  const loadTex = (url: string, repeat: boolean): Promise<THREE.Texture | null> =>
    new Promise((resolve) => {
      const src = embedded?.[url] ? `data:image/jpeg;base64,${embedded[url]}` : url;
      texLoader.load(
        src,
        (tex) => {
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.anisotropy = 4;
          if (repeat) {
            tex.wrapS = THREE.RepeatWrapping;
            tex.wrapT = THREE.RepeatWrapping;
          } else {
            tex.wrapS = THREE.ClampToEdgeWrapping;
            tex.wrapT = THREE.ClampToEdgeWrapping;
          }
          tex.needsUpdate = true;
          resolve(tex);
        },
        undefined,
        () => resolve(null)
      );
    });

  const loadGlb = (url: string): Promise<THREE.Group | null> =>
    new Promise((resolve) => {
      const b64 = embedded?.[url];
      if (b64) {
        try {
          const buf = base64ToArrayBuffer(b64);
          gltfLoader.parse(
            buf,
            '',
            (gltf) => {
              const root = new THREE.Group();
              root.add(gltf.scene);
              resolve(root);
            },
            () => resolve(null)
          );
        } catch {
          resolve(null);
        }
        return;
      }
      gltfLoader.load(
        url,
        (gltf) => {
          const root = new THREE.Group();
          root.add(gltf.scene);
          resolve(root);
        },
        undefined,
        () => resolve(null)
      );
    });

  const tasks: Promise<void>[] = [];

  for (const item of TEXTURE_MANIFEST) {
    tasks.push(
      loadTex(item.url, item.repeat).then((tex) => {
        if (tex) result.textures[item.key] = tex;
        bump(`texture:${item.key}`);
      })
    );
  }

  for (const item of PERK_TEXTURE_MANIFEST) {
    tasks.push(
      loadTex(item.url, false).then((tex) => {
        if (tex) result.textures.perks[item.id] = tex;
        bump(`perk:${item.id}`);
      })
    );
  }

  for (const id of PROP_MODEL_MANIFEST) {
    tasks.push(
      loadGlb(`./assets/models/${id}.glb`).then((grp) => {
        if (grp) result.props[id] = grp;
        bump(`model:${id}`);
      })
    );
  }

  for (const id of WEAPON_MODEL_MANIFEST) {
    tasks.push(
      loadGlb(`./assets/models/weapons/${id}.glb`).then((grp) => {
        if (grp) result.weapons[id] = grp;
        bump(`weapon:${id}`);
      })
    );
  }

  await Promise.all(tasks);
  result.ready = true;
  return result;
}
