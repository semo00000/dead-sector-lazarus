#!/usr/bin/env python3
"""
Automated parity & end-to-end smoke verification for `gpu_trainer/`:
  1. Verifies PyTorch `LazarusRNN` matches TypeScript `src/ai/NeuralNet.ts` to < 1e-5
     across 15 recurrent timesteps using the REAL Gen 96 Champion weights!
  2. Verifies fused CUDA `population_forward` matches single `LazarusRNN` to < 1e-5!
  3. Verifies `VectorizedZombiesEnv` batched stepping, Lidar, combat, and fitness metrics.
  4. Runs both `train_gpu.py --algo es` and `train_gpu.py --algo ppo` smoke tests into `/tmp/`
     and verifies exported TypeScript files parse cleanly back via `load_trained_brains_ts`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from env_cuda import VectorizedZombiesEnv
from model import (
    NN_INPUT_SIZE,
    NN_RECURRENT_SIZE,
    TOTAL_PARAMS,
    LazarusRNN,
    load_trained_brains_ts,
    population_forward,
)

ROOT = Path(__file__).resolve().parent.parent
BRAINS_TS = ROOT / "src" / "ai" / "trainedBrains.ts"


def test_pytorch_vs_typescript_parity() -> None:
    bundle = load_trained_brains_ts(BRAINS_TS)
    champ = next(m for m in bundle["milestones"] if m["id"] == "champion")
    params = torch.tensor(champ["params"], dtype=torch.float32)
    assert params.numel() == TOTAL_PARAMS

    # Deterministic sequence of 15 sensory input frames
    gen = torch.Generator().manual_seed(42)
    seq = torch.rand((15, NN_INPUT_SIZE), generator=gen) * 2.0 - 1.0

    # PyTorch forward pass
    net = LazarusRNN()
    net.load_flat_params(params)
    rec = torch.zeros((1, NN_RECURRENT_SIZE), dtype=torch.float32)
    pt_outs = []
    with torch.no_grad():
        for t in range(15):
            o, rec = net(seq[t : t + 1], rec)
            pt_outs.append(o[0].tolist())

    # TypeScript NeuralNet.ts forward pass on exact same Champion & inputs
    ts_probe = f"""
import {{ NeuralNet }} from '{ROOT}/src/ai/NeuralNet.ts';
import {{ TRAINED_BRAINS }} from '{ROOT}/src/ai/trainedBrains.ts';
const champ = TRAINED_BRAINS.milestones.find(m => m.id === 'champion');
const net = NeuralNet.fromJSON(champ);
const seq = {json.dumps(seq.tolist())};
const outs = seq.map(row => Array.from(net.forward(new Float32Array(row))));
console.log(JSON.stringify(outs));
"""
    Path("/tmp/ts_parity_probe.ts").write_text(ts_probe, encoding="utf-8")
    subprocess.run(
        ["npx", "esbuild", "/tmp/ts_parity_probe.ts", "--bundle", "--platform=node", "--format=esm", "--outfile=/tmp/ts_parity_probe.mjs"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    res = subprocess.run(["node", "/tmp/ts_parity_probe.mjs"], cwd=ROOT, check=True, capture_output=True, text=True)
    ts_outs = json.loads(res.stdout.strip())

    max_err = max(abs(pt_outs[t][i] - ts_outs[t][i]) for t in range(15) for i in range(12))
    print(f"[PASS] PyTorch vs TypeScript RNN 15-step parity max_err = {max_err:.2e} (< 1e-5)")
    assert max_err < 1e-5, f"Parity mismatch: {max_err}"

    # Verify fused population_forward matches single LazarusRNN
    pop_params = torch.stack([params, params * 0.5], dim=0)  # [2, 2404]
    obs_p = seq[0].view(1, 1, NN_INPUT_SIZE).expand(2, 3, NN_INPUT_SIZE).clone()
    rec_p = torch.zeros((2, 3, NN_RECURRENT_SIZE))
    with torch.no_grad():
        pop_out, _ = population_forward(pop_params, obs_p, rec_p)
    pop_err = (pop_out[0, 0] - torch.tensor(pt_outs[0])).abs().max().item()
    print(f"[PASS] Fused CUDA population_forward parity max_err = {pop_err:.2e} (< 1e-5)")
    assert pop_err < 1e-5


def test_vectorized_env() -> None:
    env = VectorizedZombiesEnv(batch_size=16, device="cpu")
    obs = env.reset(seed=123)
    assert obs.shape == (16, NN_INPUT_SIZE)
    assert torch.isfinite(obs).all()

    bundle = load_trained_brains_ts(BRAINS_TS)
    champ = next(m for m in bundle["milestones"] if m["id"] == "champion")
    net = LazarusRNN()
    net.load_flat_params(torch.tensor(champ["params"], dtype=torch.float32))
    rec = torch.zeros((16, NN_RECURRENT_SIZE))

    with torch.no_grad():
        for _ in range(200):
            out, rec = net(obs, rec)
            obs, rew, done = env.step(out)
            assert torch.isfinite(obs).all()
            assert torch.isfinite(rew).all()

    summary = env.summarize_indices(torch.arange(16))
    print(f"[PASS] VectorizedZombiesEnv 16x200 ticks ok: {summary}")
    assert summary["fitness"] > 0


def test_cli_smoke() -> None:
    py = sys.executable
    trainer = Path(__file__).parent / "train_gpu.py"

    # Smoke test ES (--resume from Gen 96 -> Gen 98)
    es_out = Path("/tmp/test_es_brains.ts")
    es_out.write_text(BRAINS_TS.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(
        [py, str(trainer), "--algo", "es", "--device", "cpu", "--resume", "--generations", "2", "--pop", "8", "--seeds", "2", "--episode-steps", "120", "--eval-seeds", "4", "--log-every", "1", "--out", str(es_out)],
        check=True,
    )
    b_es = load_trained_brains_ts(es_out)
    assert b_es["totalGenerations"] == 98
    print("[PASS] ES CLI --resume smoke test passed (Gen 96 -> 98)")

    # Smoke test PPO
    ppo_out = Path("/tmp/test_ppo_brains.ts")
    ppo_out.write_text(BRAINS_TS.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(
        [py, str(trainer), "--algo", "ppo", "--device", "cpu", "--resume", "--generations", "2", "--ppo-envs", "16", "--rollout-steps", "32", "--episode-steps", "120", "--eval-seeds", "4", "--log-every", "1", "--out", str(ppo_out)],
        check=True,
    )
    b_ppo = load_trained_brains_ts(ppo_out)
    assert b_ppo["totalGenerations"] == 98
    print("[PASS] PPO CLI --resume smoke test passed (Gen 96 -> 98)")


if __name__ == "__main__":
    test_pytorch_vs_typescript_parity()
    test_vectorized_env()
    test_cli_smoke()
    print("\nALL GPU TRAINER PARITY & SMOKE TESTS PASSED!")
