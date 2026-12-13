#!/usr/bin/env python3
"""
Stitches continuous `frame_0000.png..` captures from
`dead-sector-lazarus.exe --record-run <frames_dir> --seconds 30 --fps 10`
into a watchable H.264 MP4 video (`gameplay_solo_ai.mp4`) and prints key telemetry metrics.

Usage:
  .\\gpu_trainer\\.venv\\Scripts\\python.exe scripts\\encode_run_mp4.py <frames_dir> <out_mp4> [--fps 10] [--copy-to <extra_mp4>] [--cleanup-frames]
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        matches = glob.glob(
            os.path.join(
                local_app,
                "Microsoft",
                "WinGet",
                "Packages",
                "Gyan.FFmpeg*",
                "*",
                "bin",
                "ffmpeg.exe",
            )
        )
        if matches:
            return matches[0]
    raise RuntimeError(
        "ffmpeg not found on PATH or WinGet packages; install ffmpeg to encode MP4."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Encode --record-run PNG frames into an H.264 MP4 video."
    )
    parser.add_argument("frames_dir", type=Path, help="Directory containing frame_0000.png..")
    parser.add_argument("out_mp4", type=Path, help="Output MP4 file path")
    parser.add_argument("--fps", type=float, default=10.0, help="Playback FPS (default: 10)")
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Optional second destination path to copy the encoded MP4",
    )
    parser.add_argument(
        "--cleanup-frames",
        action="store_true",
        help="Delete temporary frame_*.png files after successful MP4 encode (keeps run_telemetry.json)",
    )
    args = parser.parse_args()

    frames_dir: Path = args.frames_dir
    out_mp4: Path = args.out_mp4

    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        print(f"[ERROR] No frame_*.png files found in {frames_dir}", file=sys.stderr)
        return 1

    # Prefer FPS recorded in run_telemetry.json if --fps was left at default and file exists
    telem_path = frames_dir / "run_telemetry.json"
    fps = args.fps
    telem_summary = None
    if telem_path.exists():
        try:
            telem = json.loads(telem_path.read_text(encoding="utf-8"))
            telem_summary = telem.get("summary")
            if telem_summary and "target_fps" in telem_summary and args.fps == 10.0:
                fps = float(telem_summary["target_fps"])
        except Exception as exc:
            print(f"[WARN] Could not parse {telem_path}: {exc}", file=sys.stderr)

    ffmpeg = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        f"{fps:g}",
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    print(f"[encode_run_mp4] Encoding {len(frames)} frames @ {fps:g} fps -> {out_mp4}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return proc.returncode

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    dur_s = len(frames) / max(fps, 1e-3)
    print(
        f"[encode_run_mp4] OK: {out_mp4} ({size_mb:.2f} MB, {len(frames)} frames, {dur_s:.1f}s @ {fps:g} fps)"
    )

    if args.copy_to is not None:
        args.copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_mp4, args.copy_to)
        print(f"[encode_run_mp4] Copied MP4 -> {args.copy_to}")

    if args.cleanup_frames:
        for f in frames:
            try:
                f.unlink()
            except OSError:
                pass
        print(f"[encode_run_mp4] Cleaned up {len(frames)} temporary frame PNGs (kept run_telemetry.json)")

    if telem_summary:
        print("\n=== RUN TELEMETRY SUMMARY ===")
        for k, v in telem_summary.items():
            print(f"  {k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
