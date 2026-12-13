"""
Verifies exact < 1e-5 numerical parity between PyTorch `LazarusSquadGRU` (after Float16 export)
and the compiled standalone Rust + Bevy `dead-sector-lazarus.exe` pure-Rust `LazarusSquadBrain`
across 20 recurrent 4-agent TarMAC steps (all 16 actions + all 4x4 TarMAC attention weights!).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from model_v4 import LazarusSquadGRU, NN_V4_GRU_HIDDEN_SIZE, NN_V4_INPUT_SIZE

ROOT = Path(__file__).resolve().parent.parent
CHAMPION_JSON = ROOT / "native" / "assets" / "ai" / "champion_v5.json"


def find_native_exe() -> Path:
    for p in [
        ROOT / "native" / "target" / "release" / "dead-sector-lazarus.exe",
        ROOT / "native" / "target" / "debug" / "dead-sector-lazarus.exe",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("Compiled dead-sector-lazarus.exe not found; run `cargo build` in native/.")


def main() -> None:
    if not CHAMPION_JSON.exists():
        raise FileNotFoundError(f"Missing {CHAMPION_JSON}; finish train_multimap_v5.py first.")

    data = json.loads(CHAMPION_JSON.read_text(encoding="utf-8"))
    b64 = data["weightsF16B64"]
    gen = data["generation"]

    # Load exact Float16-quantized weights into PyTorch actor (strict float32 inference)
    actor = LazarusSquadGRU()
    actor.load_f16_b64(b64)
    actor.eval()

    rng = np.random.default_rng(20261211)
    T = 20
    seq = rng.uniform(-0.85, 0.95, size=(T, 4, NN_V4_INPUT_SIZE)).astype(np.float32)

    py_out = []
    py_attn = []
    h = torch.zeros((4, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float32)
    with torch.no_grad():
        for t in range(T):
            obs_t = torch.from_numpy(seq[t])
            enc = actor.encode(obs_t)
            h = actor.gru_step(enc, h)
            fused, attn = actor.tarmac_fuse(h.view(1, 4, NN_V4_GRU_HIDDEN_SIZE))
            logits = actor._head(fused.reshape(4, NN_V4_GRU_HIDDEN_SIZE))
            out = torch.cat([torch.tanh(logits[:, :4]), torch.sigmoid(logits[:, 4:])], dim=-1)
            py_out.append(out.numpy())
            py_attn.append(attn[0].numpy())  # [4, 4]
    py_out = np.stack(py_out, axis=0)   # [T, 4, 16]
    py_attn = np.stack(py_attn, axis=0) # [T, 4, 4]

    exe = find_native_exe()
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "obs_seq.json"
        out_p = Path(td) / "rust_out.json"
        in_p.write_text(json.dumps(seq.tolist()), encoding="utf-8")
        subprocess.run([str(exe), "--parity-check", str(in_p), str(out_p)], check=True)
        res = json.loads(out_p.read_text(encoding="utf-8"))

    rs_out = np.array(res["outputs"], dtype=np.float32)
    rs_attn = np.array(res["attn"], dtype=np.float32)

    max_out_err = float(np.max(np.abs(py_out - rs_out)))
    max_attn_err = float(np.max(np.abs(py_attn - rs_attn)))

    print("=" * 84)
    print(f"  RUST <-> PYTORCH v5 ADAPTABLE 4x4 TarMAC PARITY CHECK ({exe.name})")
    print(f"  Loaded Brain  : {res['label']} (Gen {res['generation']} vs JSON Gen {gen})")
    print(f"  Recurrent Run : {T} steps x 4 agents x 16 outputs + 4x4 TarMAC Attention")
    print(f"  Max Action Err: {max_out_err:.3e}  (threshold < 1.000e-05)")
    print(f"  Max Attn Err  : {max_attn_err:.3e}  (threshold < 1.000e-05)")
    print("=" * 84)

    assert max_out_err < 1e-5, f"Action parity failed: {max_out_err}"
    assert max_attn_err < 1e-5, f"TarMAC attention parity failed: {max_attn_err}"
    print("  [PASS] Bit-accurate Rust <-> PyTorch Float16 TarMAC parity verified!")


if __name__ == "__main__":
    main()
