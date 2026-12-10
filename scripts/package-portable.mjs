import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const ROOT = path.resolve(import.meta.dirname, '..');
const DIST_SINGLE = path.join(ROOT, 'dist-single');
const DIST_WEB = path.join(ROOT, 'dist');
const PUBLIC_ASSETS = path.join(ROOT, 'public', 'assets');
const OUT_DIR = '/home/antigravity/dead-sector-portable';
const ZIP_PATH = '/home/antigravity/dead-sector-portable.zip';

function collectFiles(baseDir, relPrefix) {
  const map = {};
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.name.endsWith('.jpg') || entry.name.endsWith('.glb')) {
        const rel = path.relative(baseDir, full).split(path.sep).join('/');
        const key = `${relPrefix}/${rel}`;
        map[key] = fs.readFileSync(full).toString('base64');
      }
    }
  };
  walk(baseDir);
  return map;
}

console.log('1/4 Building standard web dist & single-file HTML bundle...');
execSync('npm run build', { cwd: ROOT, stdio: 'inherit' });
execSync('npm run build:single', { cwd: ROOT, stdio: 'inherit' });

console.log('2/4 Embedding all 17 Nano Banana textures + 21 Blender .glb models into offline HTML...');
const singleHtmlPath = path.join(DIST_SINGLE, 'index.html');
let html = fs.readFileSync(singleHtmlPath, 'utf8');
const assetMap = collectFiles(PUBLIC_ASSETS, './assets');
const assetKeys = Object.keys(assetMap);
console.log(`Embedded ${assetKeys.length} binary assets into single-file HTML.`);

const injectScript = `<script>window.__EMBEDDED_ASSETS__=${JSON.stringify(assetMap)};</script>`;
const headCloseIdx = html.indexOf('</head>');
if (headCloseIdx === -1) {
  throw new Error('Could not find </head> in dist-single/index.html');
}
html = html.slice(0, headCloseIdx) + injectScript + '\n' + html.slice(headCloseIdx);

console.log('3/4 Assembling portable folder at', OUT_DIR);
fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

// 1. Standalone 1-click offline HTML (zero install, zero server, zero CORS!)
fs.writeFileSync(path.join(OUT_DIR, 'DEAD_SECTOR_OFFLINE.html'), html, 'utf8');

// 2. Unpacked web build (optional local server hosting)
fs.cpSync(DIST_WEB, path.join(OUT_DIR, 'web'), { recursive: true });

// 3. Windows 1-click launcher
const bat = `@echo off
title DEAD SECTOR - Tactical Zombie Survival
echo ==================================================
echo   DEAD SECTOR - Tactical Zombie Survival
echo ==================================================
echo.
where python >nul 2>nul
if %errorlevel%==0 (
  echo Starting local server on http://localhost:4173 ...
  start "" "http://localhost:4173"
  cd /d "%~dp0web"
  python -m http.server 4173
  goto :eof
)
where node >nul 2>nul
if %errorlevel%==0 (
  echo Starting local server via npx serve...
  start "" "http://localhost:4173"
  npx --yes serve "%~dp0web" -l 4173
  goto :eof
)
echo Launching standalone offline game directly in browser...
start "" "%~dp0DEAD_SECTOR_OFFLINE.html"
`;
fs.writeFileSync(path.join(OUT_DIR, 'PLAY_WINDOWS.bat'), bat.replace(/\n/g, '\r\n'), 'utf8');

// 4. macOS / Linux 1-click launcher
const sh = `#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
echo "=================================================="
echo "  DEAD SECTOR - Tactical Zombie Survival"
echo "=================================================="
if command -v python3 >/dev/null 2>&1; then
  echo "Serving on http://localhost:4173 (Ctrl+C to stop)"
  (sleep 1 && (open "http://localhost:4173" 2>/dev/null || xdg-open "http://localhost:4173" 2>/dev/null || true)) &
  cd "$DIR/web"
  python3 -m http.server 4173
else
  open "$DIR/DEAD_SECTOR_OFFLINE.html" 2>/dev/null || xdg-open "$DIR/DEAD_SECTOR_OFFLINE.html"
fi
`;
const shPath = path.join(OUT_DIR, 'PLAY_MAC_LINUX.sh');
fs.writeFileSync(shPath, sh, 'utf8');
fs.chmodSync(shPath, 0o755);

// 5. Crisp README.txt
const readme = `DEAD SECTOR — TACTICAL ZOMBIE SURVIVAL (Portable Edition)
=========================================================

EASIEST WAY TO PLAY (ZERO INSTALL, 100% OFFLINE):
  -> Double-click "DEAD_SECTOR_OFFLINE.html" to open straight in
     Chrome, Edge, or Firefox!
     All 21 Blender 3D models, 17 Nano Banana PBR textures/posters,
     and the procedural Web Audio engine are bundled inside that
     single HTML file.

OPTIONAL LOCAL SERVER LAUNCHER:
  - Windows:     Double-click "PLAY_WINDOWS.bat"
  - macOS/Linux: Run "./PLAY_MAC_LINUX.sh"

CONTROLS:
  WASD              Move
  Shift / C / Space Sprint / Crouch / Jump
  Mouse / Drag      Look (click viewport to lock mouse; Arrow Keys also work)
  Left / Right Click Fire / Aim Down Sights (or Z)
  R / V / G         Reload / Melee Knife / Hold G to cook Frag Grenade
  F or E            Interact / Buy Doors, Perks, Mystery Box, Pack-a-Punch / Hold to Repair Barriers
  1 / 2 / Scroll    Switch Weapons
  M / P or ESC      Toggle Tactical Radar / Pause & Settings
`;
fs.writeFileSync(path.join(OUT_DIR, 'README.txt'), readme, 'utf8');

console.log('4/4 Creating portable ZIP archive at', ZIP_PATH);
fs.rmSync(ZIP_PATH, { force: true });
execSync(`cd /home/antigravity && python3 -m zipfile -c "${ZIP_PATH}" dead-sector-portable`, { stdio: 'inherit' });

// Also expose direct downloads inside dist/downloads/ for the Preview server
const dlDir = path.join(DIST_WEB, 'downloads');
fs.mkdirSync(dlDir, { recursive: true });
fs.copyFileSync(ZIP_PATH, path.join(dlDir, 'dead-sector-portable.zip'));
fs.copyFileSync(path.join(OUT_DIR, 'DEAD_SECTOR_OFFLINE.html'), path.join(dlDir, 'DEAD_SECTOR_OFFLINE.html'));

const htmlMB = (fs.statSync(path.join(OUT_DIR, 'DEAD_SECTOR_OFFLINE.html')).size / (1024 * 1024)).toFixed(2);
const zipMB = (fs.statSync(ZIP_PATH).size / (1024 * 1024)).toFixed(2);
console.log(`DONE! DEAD_SECTOR_OFFLINE.html: ${htmlMB} MB | dead-sector-portable.zip: ${zipMB} MB`);
