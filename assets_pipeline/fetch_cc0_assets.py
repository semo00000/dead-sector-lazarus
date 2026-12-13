"""
Project Lazarus — CC0 PBR Texture, Industrial Prop & Rigged Character Asset Fetcher
===================================================================================
Pulls real artist-made CC0 assets directly from official public APIs & repositories:
  1. Poly Haven Public API (CC0): 2K PBR texture maps (Diffuse, OpenGL Normal, ARM/Roughness)
     and sculpted PBR industrial bunker props (.gltf/.glb + textures).
  2. Official CC0/MIT rigged character .glbs (Soldier.glb with Idle/Walk/Run skeletal clips,
     Quaternius Swat.glb & sci-fi/tactical weapons).
  3. Mirrors existing sculpted .glb weapon & machine assets from `public/assets/models/` into
     `native/assets/models/` so Bevy loads everything from a clean self-contained asset root.
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE_ASSETS = ROOT / "native" / "assets"
PBR_DIR = NATIVE_ASSETS / "textures" / "pbr"
PROPS_DIR = NATIVE_ASSETS / "models" / "props"
CHARS_DIR = NATIVE_ASSETS / "models" / "characters"
WEAPONS_DIR = NATIVE_ASSETS / "models" / "weapons"
LEGACY_MODELS = ROOT / "public" / "assets" / "models"

HEADERS = {"User-Agent": "DeadSectorLazarus/1.0 (https://github.com/semo00000/dead-sector-lazarus)"}

POLYHAVEN_TEXTURES = [
    "concrete_wall_006",
    "concrete_floor_damaged_01",
    "metal_grate_rusty",
    "metal_plate_02",
    "rust_coarse_01",
    "asphalt_02",
    "corrugated_iron_02",
]

POLYHAVEN_MODELS = [
    "Barrel_01",
    "old_military_crate",
    "caged_hanging_light",
    "industrial_wall_lamp",
    "concrete_road_barrier_02",
    "ammo_box",
    "korean_fire_extinguisher_01",
    "modular_industrial_pipes_01",
]

DIRECT_GLBS = {
    CHARS_DIR / "soldier_rigged.glb": "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Soldier.glb",
    CHARS_DIR / "swat_rigged.glb": "https://raw.githubusercontent.com/trebeljahr/quaternius-showcase/main/public/glb/modular_men/Swat.glb",
}


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 256:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=45) as r:
        data = r.read()
    dest.write_bytes(data)
    return True


def fetch_polyhaven_texture(tex_id: str, res: str = "2k") -> None:
    out_dir = PBR_DIR / tex_id
    out_dir.mkdir(parents=True, exist_ok=True)
    files = fetch_json(f"https://api.polyhaven.com/files/{tex_id}")
    # Grab Diffuse, Normal (OpenGL), Roughness, Metallic/ARM if present
    wanted_maps = [
        ("Diffuse", "diffuse"),
        ("nor_gl", "normal"),
        ("Rough", "roughness"),
        ("arm", "arm"),
        ("Metal", "metallic"),
    ]
    downloaded = []
    for ph_key, local_name in wanted_maps:
        if ph_key not in files:
            continue
        res_block = files[ph_key].get(res) or files[ph_key].get("1k")
        if not res_block:
            continue
        fmt_entry = res_block.get("jpg") or res_block.get("png")
        if not fmt_entry or "url" not in fmt_entry:
            continue
        ext = "jpg" if "jpg" in res_block else "png"
        dst = out_dir / f"{local_name}.{ext}"
        download_file(fmt_entry["url"], dst)
        downloaded.append(f"{local_name}.{ext}")
    print(f"  [PBR] {tex_id:28s} -> {', '.join(downloaded)}", flush=True)


def fetch_polyhaven_model(model_id: str, res: str = "1k") -> None:
    out_dir = PROPS_DIR / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    files = fetch_json(f"https://api.polyhaven.com/files/{model_id}")
    gltf_root = files.get("gltf", {})
    res_block = gltf_root.get(res) or gltf_root.get("2k")
    if not res_block or "gltf" not in res_block:
        print(f"  [SKIP MODEL] {model_id}: no gltf block", flush=True)
        return
    entry = res_block["gltf"]
    main_url = entry["url"]
    main_name = Path(main_url).name
    download_file(main_url, out_dir / main_name)
    includes = entry.get("include", {})
    for rel_path, inc_info in includes.items():
        inc_url = inc_info["url"]
        download_file(inc_url, out_dir / rel_path)
    print(f"  [PROP] {model_id:28s} -> {main_name} (+{len(includes)} files)", flush=True)


def mirror_existing_glbs() -> None:
    if not LEGACY_MODELS.exists():
        return
    WEAPONS_DIR.mkdir(parents=True, exist_ok=True)
    legacy_weapons = LEGACY_MODELS / "weapons"
    w_count = 0
    if legacy_weapons.exists():
        for src in legacy_weapons.glob("*.glb"):
            dst = WEAPONS_DIR / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            w_count += 1
    e_count = 0
    legacy_misc = NATIVE_ASSETS / "models" / "legacy"
    legacy_misc.mkdir(parents=True, exist_ok=True)
    for src in LEGACY_MODELS.glob("*.glb"):
        dst = legacy_misc / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        e_count += 1
    print(f"  [MIRROR] Copied {w_count} weapon .glbs and {e_count} legacy entity/machine .glbs", flush=True)


def main() -> None:
    print("=" * 80)
    print("  PROJECT LAZARUS // CC0 PBR TEXTURE, PROP & RIGGED CHARACTER PIPELINE")
    print("=" * 80)
    for tex_id in POLYHAVEN_TEXTURES:
        try:
            fetch_polyhaven_texture(tex_id, res="2k")
        except Exception as e:
            print(f"  [WARN PBR] {tex_id}: {e}", flush=True)
    for model_id in POLYHAVEN_MODELS:
        try:
            fetch_polyhaven_model(model_id, res="1k")
        except Exception as e:
            print(f"  [WARN PROP] {model_id}: {e}", flush=True)
    for dst, url in DIRECT_GLBS.items():
        try:
            download_file(url, dst)
            print(f"  [CHAR] {dst.name:28s} -> {dst.stat().st_size / 1024:.0f} KB", flush=True)
        except Exception as e:
            print(f"  [WARN CHAR] {dst.name}: {e}", flush=True)
    mirror_existing_glbs()
    print("=" * 80)
    print("  DONE! Assets ready in native/assets/")


if __name__ == "__main__":
    main()
