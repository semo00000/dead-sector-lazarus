import './ui/styles.css';
import { GameEngine } from './engine/GameEngine';

function bootstrap(): void {
  const canvas = document.getElementById('game-canvas') as HTMLCanvasElement | null;
  const hudRoot = document.getElementById('hud-root') as HTMLElement | null;

  if (!canvas || !hudRoot) {
    throw new Error('DEAD SECTOR: Missing #game-canvas or #hud-root mount elements.');
  }

  const engine = new GameEngine(canvas, hudRoot);
  engine.start();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap);
} else {
  bootstrap();
}
