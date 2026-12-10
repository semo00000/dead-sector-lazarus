@echo off
title Project Lazarus v2 - RTX 5060 Ti CUDA Recurrent PPO Setup
echo ====================================================================
echo   PROJECT LAZARUS v2 // RTX 5060 Ti (Blackwell sm_120) CUDA SETUP
echo ====================================================================
echo.
cd /d "%~dp0"

if not exist ".venv" (
  echo [1/3] Creating Python virtual environment...
  python -m venv .venv
)

echo [2/3] Installing PyTorch with CUDA 12.8 (required for RTX 50-series Blackwell)...
call .venv\Scripts\activate.bat
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

echo.
echo [3/3] Verifying NVIDIA CUDA GPU...
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| Available:', torch.cuda.is_available(), '| Arch:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo.
echo ====================================================================
echo   READY! Recommended RTX 5060 Ti training commands:
echo.
echo   1) Full 3-Stage Curriculum Recurrent PPO (2,048 parallel CUDA envs):
echo      .venv\Scripts\python.exe train_gpu.py --ppo-envs 2048 --rollout-steps 64 --chunk-len 32
echo.
echo   2) Verify 1:1 PyTorch vs TypeScript 30-step GRU & Sensor Parity:
echo      .venv\Scripts\python.exe verify_parity.py
echo ====================================================================
pause
