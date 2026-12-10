@echo off
title Project Lazarus - RTX 5060 Ti CUDA Trainer Setup
echo ====================================================================
echo   PROJECT LAZARUS // RTX 5060 Ti (Blackwell sm_120) CUDA SETUP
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
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo.
echo ====================================================================
echo   READY! Recommended RTX 5060 Ti training commands:
echo.
echo   1) Resume from Gen 96 Champion with Batched CUDA ES (2,048 parallel envs):
echo      .venv\Scripts\python.exe train_gpu.py --algo es --resume --generations 300 --pop 512 --seeds 4
echo.
echo   2) Resume with Vectorized Recurrent PPO (2,048 parallel envs):
echo      .venv\Scripts\python.exe train_gpu.py --algo ppo --resume --generations 300 --ppo-envs 2048
echo.
echo   3) Train brand-new Champion from scratch (Gen 1 -> Gen 500):
echo      .venv\Scripts\python.exe train_gpu.py --algo es --generations 500 --pop 1024 --seeds 4
echo ====================================================================
pause
