"""
Project Lazarus — Exact 1:1 PyTorch Elman Recurrent Neural Network for DEAD SECTOR.

Matches `src/ai/NeuralNet.ts` bit-for-bit:
  Input(32) + Recurrent(8) = 40 -> Hidden1(32, tanh) -> Hidden2(24, tanh) -> Output(12)
  Recurrent update: rec_t = 0.85 * h2[:, :8] + 0.15 * rec_{t-1}
  Outputs:
    [0..3] (moveForward, moveStrafe, turnYaw, aimPitch): tanh in [-1, 1]
    [4..11] (sprint, fire, ads, reload, knife, interact, grenade, switchWeapon): sigmoid in (0, 1)
  Total parameters: 40*32 + 32 + 32*24 + 24 + 24*12 + 12 = 2,404 Float32 weights.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

NN_INPUT_SIZE = 32
NN_RECURRENT_SIZE = 8
NN_L1_IN_SIZE = NN_INPUT_SIZE + NN_RECURRENT_SIZE  # 40
NN_HIDDEN1_SIZE = 32
NN_HIDDEN2_SIZE = 24
NN_OUTPUT_SIZE = 12

W1_SIZE = NN_L1_IN_SIZE * NN_HIDDEN1_SIZE  # 1280
B1_SIZE = NN_HIDDEN1_SIZE                  # 32
W2_SIZE = NN_HIDDEN1_SIZE * NN_HIDDEN2_SIZE  # 768
B2_SIZE = NN_HIDDEN2_SIZE                  # 24
W3_SIZE = NN_HIDDEN2_SIZE * NN_OUTPUT_SIZE  # 288
B3_SIZE = NN_OUTPUT_SIZE                   # 12

W1_OFFSET = 0
B1_OFFSET = W1_OFFSET + W1_SIZE  # 1280
W2_OFFSET = B1_OFFSET + B1_SIZE  # 1312
B2_OFFSET = W2_OFFSET + W2_SIZE  # 2080
W3_OFFSET = B2_OFFSET + B2_SIZE  # 2104
B3_OFFSET = W3_OFFSET + W3_SIZE  # 2392
TOTAL_PARAMS = B3_OFFSET + B3_SIZE  # 2404

WEIGHT_CLAMP = 6.0
RECURRENT_NEW = 0.85
RECURRENT_DECAY = 0.15


def pack_linear_params(fc1: nn.Linear, fc2: nn.Linear, fc3: nn.Linear) -> torch.Tensor:
    """Packs fc1/fc2/fc3 weights & biases into the exact flat 2,404-element vector."""
    return torch.cat(
        [
            fc1.weight.detach().reshape(-1),
            fc1.bias.detach().reshape(-1),
            fc2.weight.detach().reshape(-1),
            fc2.bias.detach().reshape(-1),
            fc3.weight.detach().reshape(-1),
            fc3.bias.detach().reshape(-1),
        ],
        dim=0,
    ).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP)


def unpack_into_linears(flat: torch.Tensor, fc1: nn.Linear, fc2: nn.Linear, fc3: nn.Linear) -> None:
    """Loads a flat 2,404-element parameter vector into fc1/fc2/fc3 in-place."""
    if flat.numel() != TOTAL_PARAMS:
        raise ValueError(f"Expected {TOTAL_PARAMS} params, got {flat.numel()}")
    with torch.no_grad():
        fc1.weight.copy_(flat[W1_OFFSET:B1_OFFSET].view(NN_HIDDEN1_SIZE, NN_L1_IN_SIZE))
        fc1.bias.copy_(flat[B1_OFFSET:W2_OFFSET])
        fc2.weight.copy_(flat[W2_OFFSET:B2_OFFSET].view(NN_HIDDEN2_SIZE, NN_HIDDEN1_SIZE))
        fc2.bias.copy_(flat[B2_OFFSET:W3_OFFSET])
        fc3.weight.copy_(flat[W3_OFFSET:B3_OFFSET].view(NN_OUTPUT_SIZE, NN_HIDDEN2_SIZE))
        fc3.bias.copy_(flat[B3_OFFSET:TOTAL_PARAMS])


def xavier_flat_params(device: torch.device | str = "cpu", generator: torch.Generator | None = None) -> torch.Tensor:
    """Creates Xavier-uniform initialized flat 2,404 params matching NeuralNet.createRandom()."""
    p = torch.empty(TOTAL_PARAMS, dtype=torch.float32, device=device)
    lim1 = math.sqrt(6.0 / (NN_L1_IN_SIZE + NN_HIDDEN1_SIZE))
    lim2 = math.sqrt(6.0 / (NN_HIDDEN1_SIZE + NN_HIDDEN2_SIZE))
    lim3 = math.sqrt(6.0 / (NN_HIDDEN2_SIZE + NN_OUTPUT_SIZE))
    p[W1_OFFSET:B1_OFFSET].uniform_(-lim1, lim1, generator=generator)
    p[B1_OFFSET:W2_OFFSET].uniform_(-0.08, 0.08, generator=generator)
    p[W2_OFFSET:B2_OFFSET].uniform_(-lim2, lim2, generator=generator)
    p[B2_OFFSET:W3_OFFSET].uniform_(-0.08, 0.08, generator=generator)
    p[W3_OFFSET:B3_OFFSET].uniform_(-lim3, lim3, generator=generator)
    p[B3_OFFSET:TOTAL_PARAMS].uniform_(-0.10, 0.10, generator=generator)
    return p


class LazarusRNN(nn.Module):
    """Single-policy Elman RNN (supports arbitrary batch size B of parallel environments)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(NN_L1_IN_SIZE, NN_HIDDEN1_SIZE)
        self.fc2 = nn.Linear(NN_HIDDEN1_SIZE, NN_HIDDEN2_SIZE)
        self.fc3 = nn.Linear(NN_HIDDEN2_SIZE, NN_OUTPUT_SIZE)
        self.load_flat_params(xavier_flat_params())

    def load_flat_params(self, flat: torch.Tensor) -> None:
        unpack_into_linears(flat.to(self.fc1.weight.device, dtype=torch.float32), self.fc1, self.fc2, self.fc3)

    def export_flat_params(self) -> torch.Tensor:
        return pack_linear_params(self.fc1, self.fc2, self.fc3)

    def forward_logits(self, x: torch.Tensor, rec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (raw_logits [B, 12], next_rec [B, 8], h2 [B, 24])."""
        l1_in = torch.cat([x, rec], dim=-1)
        h1 = torch.tanh(self.fc1(l1_in))
        h2 = torch.tanh(self.fc2(h1))
        next_rec = RECURRENT_NEW * h2[:, :NN_RECURRENT_SIZE] + RECURRENT_DECAY * rec
        logits = self.fc3(h2)
        return logits, next_rec, h2

    def forward(self, x: torch.Tensor, rec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact parity with TypeScript NeuralNet.forward(): returns (outputs [B, 12], next_rec [B, 8])."""
        logits, next_rec, _ = self.forward_logits(x, rec)
        out_cont = torch.tanh(logits[:, :4])
        out_disc = torch.sigmoid(logits[:, 4:])
        return torch.cat([out_cont, out_disc], dim=-1), next_rec


class LazarusPPOActorCritic(nn.Module):
    """
    Recurrent PPO Actor-Critic wrapping LazarusRNN.
    The actor head IS the exact 2,404-param LazarusRNN; the value critic is discarded on export
    so the trained policy drops straight into DEAD SECTOR's browser NeuralNet with zero overhead!
    """

    def __init__(self) -> None:
        super().__init__()
        self.actor = LazarusRNN()
        # Learnable log-std for the 4 continuous axes during stochastic PPO exploration
        self.log_std = nn.Parameter(torch.full((4,), -0.65, dtype=torch.float32))
        # Separate deeper critic MLP reading [obs(32) | h2(24)] -> scalar value V(s)
        self.critic = nn.Sequential(
            nn.Linear(NN_INPUT_SIZE + NN_HIDDEN2_SIZE, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        rec: torch.Tensor,
        action_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          env_outputs [B, 12]: deterministic/squashed outputs in exact NeuralNet format
          raw_action  [B, 12]: unsquashed continuous + binary discrete actions for log-prob replay
          log_prob    [B]
          entropy     [B]
          value       [B]
          next_rec    [B, 8]
        """
        logits, next_rec, h2 = self.actor.forward_logits(obs, rec)
        cont_mean = torch.tanh(logits[:, :4])
        cont_std = torch.exp(self.log_std.clamp(-2.5, 0.4)).unsqueeze(0).expand_as(cont_mean)
        disc_logits = logits[:, 4:]

        cont_dist = torch.distributions.Normal(cont_mean, cont_std)
        disc_dist = torch.distributions.Bernoulli(logits=disc_logits)

        if action_raw is None:
            a_cont = cont_dist.sample()
            a_disc = disc_dist.sample()
            action_raw = torch.cat([a_cont, a_disc], dim=-1)
        else:
            a_cont = action_raw[:, :4]
            a_disc = action_raw[:, 4:]

        log_prob = cont_dist.log_prob(a_cont).sum(dim=-1) + disc_dist.log_prob(a_disc).sum(dim=-1)
        entropy = cont_dist.entropy().sum(dim=-1) + disc_dist.entropy().sum(dim=-1)

        # Map sampled actions to exact NeuralNet output format:
        # cont clamped to [-1, 1]; discrete binary mapped to 0.99 / 0.01 so threshold checks match!
        env_cont = a_cont.clamp(-1.0, 1.0)
        env_disc = a_disc * 0.98 + 0.01
        env_outputs = torch.cat([env_cont, env_disc], dim=-1)

        value = self.critic(torch.cat([obs, h2], dim=-1)).squeeze(-1)
        return env_outputs, action_raw, log_prob, entropy, value, next_rec


def population_forward(
    pop_params: torch.Tensor,
    obs: torch.Tensor,
    rec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused CUDA forward pass for P DIFFERENT neural networks simultaneously across S parallel seeds each!
    Args:
      pop_params: [P, 2404] Float32
      obs:        [P, S, 32] Float32
      rec:        [P, S, 8]  Float32
    Returns:
      outputs:    [P, S, 12]
      next_rec:   [P, S, 8]
    """
    P = pop_params.shape[0]
    w1 = pop_params[:, W1_OFFSET:B1_OFFSET].view(P, NN_HIDDEN1_SIZE, NN_L1_IN_SIZE)
    b1 = pop_params[:, B1_OFFSET:W2_OFFSET]
    w2 = pop_params[:, W2_OFFSET:B2_OFFSET].view(P, NN_HIDDEN2_SIZE, NN_HIDDEN1_SIZE)
    b2 = pop_params[:, B2_OFFSET:W3_OFFSET]
    w3 = pop_params[:, W3_OFFSET:B3_OFFSET].view(P, NN_OUTPUT_SIZE, NN_HIDDEN2_SIZE)
    b3 = pop_params[:, B3_OFFSET:TOTAL_PARAMS]

    l1_in = torch.cat([obs, rec], dim=-1)  # [P, S, 40]
    h1 = torch.tanh(torch.einsum("psi,poi->pso", l1_in, w1) + b1.unsqueeze(1))
    h2 = torch.tanh(torch.einsum("psi,poi->pso", h1, w2) + b2.unsqueeze(1))
    next_rec = RECURRENT_NEW * h2[:, :, :NN_RECURRENT_SIZE] + RECURRENT_DECAY * rec
    logits = torch.einsum("psi,poi->pso", h2, w3) + b3.unsqueeze(1)

    out_cont = torch.tanh(logits[:, :, :4])
    out_disc = torch.sigmoid(logits[:, :, 4:])
    return torch.cat([out_cont, out_disc], dim=-1), next_rec


# ============================================================================
# 1:1 Serialization with src/ai/trainedBrains.ts
# ============================================================================

def load_trained_brains_ts(ts_path: str | Path) -> dict[str, Any]:
    """Parses `export const TRAINED_BRAINS: TrainedBrainBundle = { ... };` directly."""
    text = Path(ts_path).read_text(encoding="utf-8")
    match = re.search(r"export\s+const\s+TRAINED_BRAINS\s*:\s*TrainedBrainBundle\s*=\s*(\{[\s\S]*\})\s*;\s*$", text)
    if not match:
        raise ValueError(f"Could not locate TRAINED_BRAINS JSON object inside {ts_path}")
    return json.loads(match.group(1))


def write_trained_brains_ts(ts_path: str | Path, bundle: dict[str, Any]) -> None:
    """Writes a valid, strictly-typed `src/ai/trainedBrains.ts` file ready for Vite & TypeScript."""
    # Round params to 4 decimals for compact repo diffs (matches NeuralNet.toJSON)
    clean_bundle = json.loads(json.dumps(bundle))
    for m in clean_bundle.get("milestones", []):
        m["params"] = [round(float(v), 4) for v in m["params"]]

    header = (
        "// Auto-generated by Project Lazarus Trainer (scripts/train-ai.ts or gpu_trainer/train_gpu.py)\n"
        "// Exact 2,404-parameter Elman Recurrent Neural Network checkpoints & evolution history.\n"
        "import type { TrainedBrainBundle } from './types';\n\n"
        "export const TRAINED_BRAINS: TrainedBrainBundle = "
    )
    body = json.dumps(clean_bundle, indent=2)
    Path(ts_path).write_text(header + body + ";\n", encoding="utf-8")
