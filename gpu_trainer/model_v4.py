"""
Project Lazarus v4 — Exact 1:1 PyTorch GRU-256 + 4x4 Multi-Head TarMAC Squad Attention (`gru_v4`)
+ CTDE MAPPO + Squad-Grouped SIL + NGU/RND.

Decentralized Actor with Differentiable 4x4 Multi-Head Squad Attention (TarMAC, 1:1 parity with `src/ai/NeuralNet.ts`):
  Obs(168) -> ObsNorm(clamp [-5, 5])
          -> Linear(168 -> 256) + LayerNorm(256, eps=1e-5) + SiLU
          -> GRU(256 -> 256)
          -> 4x4 Multi-Head Squad Attention (TarMAC: 4 heads x 16d = 64d) over all 4 bots' GRU-256 hidden states:
               Q, K, V = Linear(256 -> 64)
               ctx = softmax(Q @ K^T / sqrt(16)) @ V
               h_fused = h + comm_out(ctx)    (Zero-Init Residual for ZERO-DRIFT v3 warm-start!)
          -> Linear(256 -> 128) + LayerNorm(128, eps=1e-5) + SiLU
          -> Linear(128 -> 16)
               [0..3]  (moveForward, moveStrafe, turnYaw, aimPitch): tanh in [-1, 1]
               [4..15] (sprint, fire, ads, reload, knife, interact/revive, grenade,
                        switchWeapon, jump, crouchSlide, monkeyBomb, fieldUpgrade): sigmoid in (0, 1)

Total trainable actor parameters: 539,728 Float32 weights (+ 336 obs-norm = 540,064 floats).
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    OBS_NORM_CLIP,
    WEIGHT_CLAMP,
    PopArtValueHead,
    RNDModule,
    run_reset_aware_fused_gru,
)

NN_V4_INPUT_SIZE = 168
NN_V4_ENCODER_SIZE = 256
NN_V4_GRU_HIDDEN_SIZE = 256
NN_V4_TARMAC_HEADS = 4
NN_V4_TARMAC_DIM = 16
NN_V4_TARMAC_TOTAL = NN_V4_TARMAC_HEADS * NN_V4_TARMAC_DIM  # 64
NN_V4_HEAD_HIDDEN_SIZE = 128
NN_V4_OUTPUT_SIZE = 16

DISC_START = 4
DISC_END = 16  # 12 human + Field Upgrade buttons

SQUAD_SIZE = 4
SQUAD_PRIV_SIZE = 44
SQUAD_RND_FEAT_SIZE = 40

# Exact flat buffer offsets matching `src/ai/NeuralNet.ts` (`gru_v4` TarMAC) 1:1
V4_OBS_MEAN_SIZE = NN_V4_INPUT_SIZE
V4_OBS_INVSTD_SIZE = NN_V4_INPUT_SIZE
V4_ENC_W_SIZE = NN_V4_ENCODER_SIZE * NN_V4_INPUT_SIZE
V4_ENC_B_SIZE = NN_V4_ENCODER_SIZE
V4_LN_W_SIZE = NN_V4_ENCODER_SIZE
V4_LN_B_SIZE = NN_V4_ENCODER_SIZE
V4_GRU_GATES = 3 * NN_V4_GRU_HIDDEN_SIZE  # 768
V4_GRU_WIH_SIZE = V4_GRU_GATES * NN_V4_ENCODER_SIZE
V4_GRU_BIH_SIZE = V4_GRU_GATES
V4_GRU_WHH_SIZE = V4_GRU_GATES * NN_V4_GRU_HIDDEN_SIZE
V4_GRU_BHH_SIZE = V4_GRU_GATES

V4_TARMAC_Q_W_SIZE = NN_V4_TARMAC_TOTAL * NN_V4_GRU_HIDDEN_SIZE
V4_TARMAC_Q_B_SIZE = NN_V4_TARMAC_TOTAL
V4_TARMAC_K_W_SIZE = NN_V4_TARMAC_TOTAL * NN_V4_GRU_HIDDEN_SIZE
V4_TARMAC_K_B_SIZE = NN_V4_TARMAC_TOTAL
V4_TARMAC_V_W_SIZE = NN_V4_TARMAC_TOTAL * NN_V4_GRU_HIDDEN_SIZE
V4_TARMAC_V_B_SIZE = NN_V4_TARMAC_TOTAL
V4_TARMAC_OUT_W_SIZE = NN_V4_GRU_HIDDEN_SIZE * NN_V4_TARMAC_TOTAL
V4_TARMAC_OUT_B_SIZE = NN_V4_GRU_HIDDEN_SIZE

V4_HEAD1_W_SIZE = NN_V4_HEAD_HIDDEN_SIZE * NN_V4_GRU_HIDDEN_SIZE
V4_HEAD1_B_SIZE = NN_V4_HEAD_HIDDEN_SIZE
V4_HEAD1_LNW_SIZE = NN_V4_HEAD_HIDDEN_SIZE
V4_HEAD1_LNB_SIZE = NN_V4_HEAD_HIDDEN_SIZE
V4_HEAD2_W_SIZE = NN_V4_OUTPUT_SIZE * NN_V4_HEAD_HIDDEN_SIZE
V4_HEAD2_B_SIZE = NN_V4_OUTPUT_SIZE

V4_TOTAL_TRAINABLE_PARAMS = (
    V4_ENC_W_SIZE
    + V4_ENC_B_SIZE
    + V4_LN_W_SIZE
    + V4_LN_B_SIZE
    + V4_GRU_WIH_SIZE
    + V4_GRU_BIH_SIZE
    + V4_GRU_WHH_SIZE
    + V4_GRU_BHH_SIZE
    + V4_TARMAC_Q_W_SIZE
    + V4_TARMAC_Q_B_SIZE
    + V4_TARMAC_K_W_SIZE
    + V4_TARMAC_K_B_SIZE
    + V4_TARMAC_V_W_SIZE
    + V4_TARMAC_V_B_SIZE
    + V4_TARMAC_OUT_W_SIZE
    + V4_TARMAC_OUT_B_SIZE
    + V4_HEAD1_W_SIZE
    + V4_HEAD1_B_SIZE
    + V4_HEAD1_LNW_SIZE
    + V4_HEAD1_LNB_SIZE
    + V4_HEAD2_W_SIZE
    + V4_HEAD2_B_SIZE
)  # 539,728

V4_TOTAL_BUFFER_FLOATS = V4_OBS_MEAN_SIZE + V4_OBS_INVSTD_SIZE + V4_TOTAL_TRAINABLE_PARAMS  # 540,064


def encode_f32_to_f16_b64_v4(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().numpy().astype("<f2")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_f16_b64_to_f32_v4(b64: str, expected_len: int = V4_TOTAL_BUFFER_FLOATS) -> torch.Tensor:
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if arr.size != expected_len:
        raise ValueError(f"Expected {expected_len} f16 floats, decoded {arr.size}")
    return torch.from_numpy(arr.copy())


class LazarusSquadGRU(nn.Module):
    """
    Exact 1:1 PyTorch GRU-256 + 4x4 Multi-Head TarMAC Squad Attention Policy (`gru_v4`)
    matching `src/ai/NeuralNet.ts`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(NN_V4_INPUT_SIZE, dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.ones(NN_V4_INPUT_SIZE, dtype=torch.float32))

        self.enc_fc = nn.Linear(NN_V4_INPUT_SIZE, NN_V4_ENCODER_SIZE)
        self.enc_ln = nn.LayerNorm(NN_V4_ENCODER_SIZE, eps=1e-5)
        self.gru = nn.GRU(NN_V4_ENCODER_SIZE, NN_V4_GRU_HIDDEN_SIZE, num_layers=1, batch_first=False)

        # Differentiable 4x4 Multi-Head Squad Attention (TarMAC) over GRU-256 latents
        self.comm_q = nn.Linear(NN_V4_GRU_HIDDEN_SIZE, NN_V4_TARMAC_TOTAL)
        self.comm_k = nn.Linear(NN_V4_GRU_HIDDEN_SIZE, NN_V4_TARMAC_TOTAL)
        self.comm_v = nn.Linear(NN_V4_GRU_HIDDEN_SIZE, NN_V4_TARMAC_TOTAL)
        self.comm_out = nn.Linear(NN_V4_TARMAC_TOTAL, NN_V4_GRU_HIDDEN_SIZE)

        self.head1 = nn.Linear(NN_V4_GRU_HIDDEN_SIZE, NN_V4_HEAD_HIDDEN_SIZE)
        self.head1_ln = nn.LayerNorm(NN_V4_HEAD_HIDDEN_SIZE, eps=1e-5)
        self.head2 = nn.Linear(NN_V4_HEAD_HIDDEN_SIZE, NN_V4_OUTPUT_SIZE)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.enc_fc.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.enc_fc.bias)
        nn.init.ones_(self.enc_ln.weight)
        nn.init.zeros_(self.enc_ln.bias)

        nn.init.orthogonal_(self.gru.weight_ih_l0)
        nn.init.orthogonal_(self.gru.weight_hh_l0)
        nn.init.zeros_(self.gru.bias_ih_l0)
        nn.init.zeros_(self.gru.bias_hh_l0)

        # TarMAC Q/K/V orthogonal; Residual output projection ZERO-INIT for zero-drift warm-start!
        nn.init.orthogonal_(self.comm_q.weight, gain=1.0)
        nn.init.zeros_(self.comm_q.bias)
        nn.init.orthogonal_(self.comm_k.weight, gain=1.0)
        nn.init.zeros_(self.comm_k.bias)
        nn.init.orthogonal_(self.comm_v.weight, gain=1.0)
        nn.init.zeros_(self.comm_v.bias)
        nn.init.zeros_(self.comm_out.weight)
        nn.init.zeros_(self.comm_out.bias)

        nn.init.orthogonal_(self.head1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.head1.bias)
        nn.init.ones_(self.head1_ln.weight)
        nn.init.zeros_(self.head1_ln.bias)
        nn.init.orthogonal_(self.head2.weight, gain=0.05)
        nn.init.zeros_(self.head2.bias)

        with torch.no_grad():
            disc_priors = torch.tensor(
                [-0.10, 0.18, -0.90, -1.30, -1.10, -0.65, -2.00, -2.20, -1.50, -1.10, -1.90, -1.25],
                dtype=torch.float32,
            )
            self.head2.bias[DISC_START:DISC_END].copy_(disc_priors)

    def gru_step(self, enc: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return torch._VF.gru_cell(
            enc, h, self.gru.weight_ih_l0, self.gru.weight_hh_l0, self.gru.bias_ih_l0, self.gru.bias_hh_l0
        )

    def set_obs_norm(self, mean: torch.Tensor, inv_std: torch.Tensor) -> None:
        with torch.no_grad():
            self.obs_mean.copy_(mean.to(self.obs_mean.device, dtype=torch.float32))
            self.obs_inv_std.copy_(inv_std.to(self.obs_inv_std.device, dtype=torch.float32))

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs - self.obs_mean) * self.obs_inv_std).clamp(-OBS_NORM_CLIP, OBS_NORM_CLIP)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return F.silu(self.enc_ln(self.enc_fc(self.normalize_obs(obs))))

    def tarmac_fuse(self, h_squad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable 4x4 Multi-Head Targeted Squad Attention (TarMAC) over GRU-256 hidden states.
        Input `h_squad`: `[..., A, 256]` (supports `[S, 4, 256]`, `[L, M_s, 4, 256]`, or solo `[B, 1, 256]`).
        Returns: `(h_fused [..., A, 256], mean_attn [..., A, A])`.
        """
        lead = h_squad.shape[:-2]
        A = h_squad.shape[-2]
        H = NN_V4_TARMAC_HEADS
        D = NN_V4_TARMAC_DIM

        q = self.comm_q(h_squad).view(*lead, A, H, D).transpose(-3, -2)  # [..., H, A, D]
        k = self.comm_k(h_squad).view(*lead, A, H, D).transpose(-3, -2)
        v = self.comm_v(h_squad).view(*lead, A, H, D).transpose(-3, -2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(float(D)))  # [..., H, A, A]
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(-3, -2).reshape(*lead, A, NN_V4_TARMAC_TOTAL)
        fused = h_squad + self.comm_out(ctx)
        return fused, attn.mean(dim=-3)

    def _head(self, h_fused: torch.Tensor) -> torch.Tensor:
        return self.head2(F.silu(self.head1_ln(self.head1(h_fused))))

    def forward_squad(
        self, obs: torch.Tensor, h: torch.Tensor, squad_size: int = SQUAD_SIZE
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Exact deterministic browser inference parity for `S` squads (`N = S * squad_size`).
        `obs`: `[N, 168]`, `h`: `[N, 256]` -> returns `(outputs [N, 16], next_h [N, 256])`.
        """
        N = obs.shape[0]
        assert N % squad_size == 0, f"Batch {N} must be divisible by squad_size {squad_size}"
        S = N // squad_size
        enc = self.encode(obs)
        next_h = self.gru_step(enc, h)
        fused, _ = self.tarmac_fuse(next_h.view(S, squad_size, NN_V4_GRU_HIDDEN_SIZE))
        logits = self._head(fused.reshape(N, NN_V4_GRU_HIDDEN_SIZE))
        out_move = torch.tanh(logits[:, :4])
        out_disc = torch.sigmoid(logits[:, DISC_START:DISC_END])
        return torch.cat([out_move, out_disc], dim=-1), next_h

    def forward_solo(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_squad(obs, h, squad_size=1)

    def forward(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sq = SQUAD_SIZE if (obs.shape[0] % SQUAD_SIZE == 0) else 1
        return self.forward_squad(obs, h, squad_size=sq)

    def export_flat_buffer(self) -> torch.Tensor:
        parts = [
            self.obs_mean.detach().reshape(-1),
            self.obs_inv_std.detach().reshape(-1),
            self.enc_fc.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.enc_fc.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.enc_ln.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.enc_ln.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.weight_ih_l0.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.bias_ih_l0.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.weight_hh_l0.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.bias_hh_l0.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_q.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_q.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_k.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_k.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_v.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_v.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_out.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.comm_out.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1_ln.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1_ln.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head2.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head2.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
        ]
        flat = torch.cat(parts, dim=0)
        assert flat.numel() == V4_TOTAL_BUFFER_FLOATS, f"Expected {V4_TOTAL_BUFFER_FLOATS}, got {flat.numel()}"
        return flat

    def load_flat_buffer(self, flat: torch.Tensor) -> None:
        if flat.numel() != V4_TOTAL_BUFFER_FLOATS:
            raise ValueError(f"Expected {V4_TOTAL_BUFFER_FLOATS} floats, got {flat.numel()}")
        f = flat.to(self.enc_fc.weight.device, dtype=torch.float32)
        off = 0

        def take(n: int) -> torch.Tensor:
            nonlocal off
            sl = f[off : off + n]
            off += n
            return sl

        with torch.no_grad():
            self.obs_mean.copy_(take(V4_OBS_MEAN_SIZE))
            self.obs_inv_std.copy_(take(V4_OBS_INVSTD_SIZE))
            self.enc_fc.weight.copy_(take(V4_ENC_W_SIZE).view(NN_V4_ENCODER_SIZE, NN_V4_INPUT_SIZE))
            self.enc_fc.bias.copy_(take(V4_ENC_B_SIZE))
            self.enc_ln.weight.copy_(take(V4_LN_W_SIZE))
            self.enc_ln.bias.copy_(take(V4_LN_B_SIZE))
            self.gru.weight_ih_l0.copy_(take(V4_GRU_WIH_SIZE).view(V4_GRU_GATES, NN_V4_ENCODER_SIZE))
            self.gru.bias_ih_l0.copy_(take(V4_GRU_BIH_SIZE))
            self.gru.weight_hh_l0.copy_(take(V4_GRU_WHH_SIZE).view(V4_GRU_GATES, NN_V4_GRU_HIDDEN_SIZE))
            self.gru.bias_hh_l0.copy_(take(V4_GRU_BHH_SIZE))
            self.comm_q.weight.copy_(take(V4_TARMAC_Q_W_SIZE).view(NN_V4_TARMAC_TOTAL, NN_V4_GRU_HIDDEN_SIZE))
            self.comm_q.bias.copy_(take(V4_TARMAC_Q_B_SIZE))
            self.comm_k.weight.copy_(take(V4_TARMAC_K_W_SIZE).view(NN_V4_TARMAC_TOTAL, NN_V4_GRU_HIDDEN_SIZE))
            self.comm_k.bias.copy_(take(V4_TARMAC_K_B_SIZE))
            self.comm_v.weight.copy_(take(V4_TARMAC_V_W_SIZE).view(NN_V4_TARMAC_TOTAL, NN_V4_GRU_HIDDEN_SIZE))
            self.comm_v.bias.copy_(take(V4_TARMAC_V_B_SIZE))
            self.comm_out.weight.copy_(take(V4_TARMAC_OUT_W_SIZE).view(NN_V4_GRU_HIDDEN_SIZE, NN_V4_TARMAC_TOTAL))
            self.comm_out.bias.copy_(take(V4_TARMAC_OUT_B_SIZE))
            self.head1.weight.copy_(take(V4_HEAD1_W_SIZE).view(NN_V4_HEAD_HIDDEN_SIZE, NN_V4_GRU_HIDDEN_SIZE))
            self.head1.bias.copy_(take(V4_HEAD1_B_SIZE))
            self.head1_ln.weight.copy_(take(V4_HEAD1_LNW_SIZE))
            self.head1_ln.bias.copy_(take(V4_HEAD1_LNB_SIZE))
            self.head2.weight.copy_(take(V4_HEAD2_W_SIZE).view(NN_V4_OUTPUT_SIZE, NN_V4_HEAD_HIDDEN_SIZE))
            self.head2.bias.copy_(take(V4_HEAD2_B_SIZE))
        assert off == V4_TOTAL_BUFFER_FLOATS

    def export_f16_b64(self) -> str:
        return encode_f32_to_f16_b64_v4(self.export_flat_buffer())

    def load_f16_b64(self, b64: str) -> None:
        self.load_flat_buffer(decode_f16_b64_to_f32_v4(b64, V4_TOTAL_BUFFER_FLOATS))


class LazarusSquadMAPPO(nn.Module):
    """
    Centralized Training, Decentralized Execution (CTDE) Multi-Agent Recurrent PPO with TarMAC:
      - Actor:  Shared `LazarusSquadGRU` (539,728 params) with differentiable 4x4 Multi-Head
                Squad Attention over the 4 operators' GRU-256 hidden states.
      - Critic: Centralized `GRU-256` reading `[own_obs(168) | squad_mean_obs(168) | global_priv(44)]` = 380 dims
                with Dual PopArt value heads (`V_ext` + `V_int`, `beta=0.05`).
      - RND:    Lifelong curiosity module over 40-dim squad state features (modulated by episodic NGU).
    """

    def __init__(self) -> None:
        super().__init__()
        self.actor = LazarusSquadGRU()
        # Only 4 continuous motor exploration dims: [moveFwd, moveStrafe, turnYaw, aimPitch]
        self.log_std = nn.Parameter(torch.tensor([-0.55, -0.55, -0.75, -0.90], dtype=torch.float32))

        critic_in = NN_V4_INPUT_SIZE * 2 + SQUAD_PRIV_SIZE  # 380
        self.critic_enc = nn.Linear(critic_in, NN_V4_ENCODER_SIZE)
        self.critic_ln = nn.LayerNorm(NN_V4_ENCODER_SIZE, eps=1e-5)
        self.critic_gru = nn.GRU(NN_V4_ENCODER_SIZE, NN_V4_GRU_HIDDEN_SIZE, num_layers=1, batch_first=False)
        self.critic_head = nn.Linear(NN_V4_GRU_HIDDEN_SIZE, NN_V4_HEAD_HIDDEN_SIZE)
        self.critic_head_ln = nn.LayerNorm(NN_V4_HEAD_HIDDEN_SIZE, eps=1e-5)
        self.critic_popart_ext = PopArtValueHead(NN_V4_HEAD_HIDDEN_SIZE, beta=0.05)
        self.critic_popart_int = PopArtValueHead(NN_V4_HEAD_HIDDEN_SIZE, beta=0.05)

        self.rnd = RNDModule(SQUAD_RND_FEAT_SIZE, hidden=128, out_dim=64)

        nn.init.orthogonal_(self.critic_enc.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_enc.bias)
        nn.init.orthogonal_(self.critic_gru.weight_ih_l0)
        nn.init.orthogonal_(self.critic_gru.weight_hh_l0)
        nn.init.zeros_(self.critic_gru.bias_ih_l0)
        nn.init.zeros_(self.critic_gru.bias_hh_l0)
        nn.init.orthogonal_(self.critic_head.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_head.bias)

    def _clamped_std(self) -> torch.Tensor:
        return torch.exp(self.log_std.clamp(-2.5, -0.25))

    def _critic_step(
        self,
        norm_obs: torch.Tensor,
        team_mean_norm_obs: torch.Tensor,
        priv: torch.Tensor,
        hc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_in = torch.cat([norm_obs, team_mean_norm_obs, priv], dim=-1)
        c_enc = F.silu(self.critic_ln(self.critic_enc(c_in)))
        next_hc = torch._VF.gru_cell(
            c_enc,
            hc,
            self.critic_gru.weight_ih_l0,
            self.critic_gru.weight_hh_l0,
            self.critic_gru.bias_ih_l0,
            self.critic_gru.bias_hh_l0,
        )
        c_feat = F.silu(self.critic_head_ln(self.critic_head(next_hc)))
        v_ext = self.critic_popart_ext.forward_denormalized(c_feat)
        v_int = self.critic_popart_int.forward_denormalized(c_feat)
        return v_ext, v_int, next_hc

    @torch.no_grad()
    def act_step(
        self,
        obs: torch.Tensor,
        team_mean_obs: torch.Tensor,
        priv: torch.Tensor,
        ha: torch.Tensor,
        hc: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single 20Hz rollout step across `S` squads (`N = S * 4` agents) with 4x4 TarMAC attention."""
        N = obs.shape[0]
        S = N // SQUAD_SIZE
        norm_obs = self.actor.normalize_obs(obs)
        team_norm = self.actor.normalize_obs(team_mean_obs)
        enc = F.silu(self.actor.enc_ln(self.actor.enc_fc(norm_obs)))
        next_ha = self.actor.gru_step(enc, ha)

        # Differentiable 4x4 Multi-Head Squad Attention over all 4 bots' GRU-256 hidden states!
        fused_ha, mean_attn = self.actor.tarmac_fuse(next_ha.view(S, SQUAD_SIZE, NN_V4_GRU_HIDDEN_SIZE))
        logits = self.actor._head(fused_ha.reshape(N, NN_V4_GRU_HIDDEN_SIZE))

        move_mean = torch.tanh(logits[:, :4])
        disc_logits = logits[:, DISC_START:DISC_END]
        cont_std = self._clamped_std().unsqueeze(0).expand_as(move_mean)

        if deterministic:
            a_cont = move_mean
            a_disc = (disc_logits > 0.0).float()
            env_out = torch.cat([move_mean, torch.sigmoid(disc_logits)], dim=-1)
            log_prob = torch.zeros(N, dtype=torch.float32, device=obs.device)
        else:
            cont_dist = torch.distributions.Normal(move_mean, cont_std)
            disc_dist = torch.distributions.Bernoulli(logits=disc_logits)
            a_cont = cont_dist.sample()
            a_disc = disc_dist.sample()
            # Mask discrete actions for downed/bled-out agents AND mask action #15 (fieldUpgrade)
            # strictly to ticks where agent is alive AND field_charge >= 0.999!
            alive_ag = (obs[:, 118] < 0.5).float()
            field_rdy = ((obs[:, 116] >= 0.999) & (obs[:, 118] < 0.5)).float()
            disc_lp = disc_dist.log_prob(a_disc)
            disc_lp = torch.cat(
                [disc_lp[:, :11] * alive_ag[:, None], disc_lp[:, 11:12] * field_rdy[:, None]],
                dim=-1,
            )
            log_prob = cont_dist.log_prob(a_cont).sum(dim=-1) + disc_lp.sum(dim=-1)
            env_out = torch.cat([a_cont.clamp(-1.0, 1.0), a_disc * 0.98 + 0.01], dim=-1)

        raw_act = torch.cat([a_cont, a_disc], dim=-1)  # [N, 16]
        v_ext, v_int, next_hc = self._critic_step(norm_obs, team_norm, priv, hc)
        return env_out, raw_act, log_prob, v_ext, v_int, next_ha, next_hc, mean_attn

    @torch.no_grad()
    def get_value_step(
        self, obs: torch.Tensor, team_mean_obs: torch.Tensor, priv: torch.Tensor, hc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_obs = self.actor.normalize_obs(obs)
        team_norm = self.actor.normalize_obs(team_mean_obs)
        v_ext, v_int, _ = self._critic_step(norm_obs, team_norm, priv, hc)
        return v_ext, v_int

    def evaluate_squad_sequence(
        self,
        obs_seq: torch.Tensor,        # [L, M_s, 4, 168]
        team_obs_seq: torch.Tensor,   # [L, M_s, 4, 168]
        priv_seq: torch.Tensor,       # [L, M_s, 4, 44]
        act_seq: torch.Tensor,        # [L, M_s, 4, 16]
        ha0: torch.Tensor,            # [M_s, 4, 256]
        hc0: torch.Tensor,            # [M_s, 4, 256]
        ep_start_seq: torch.Tensor,   # [L, M_s, 4]
        detach_std: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Squad-Grouped Fused cuDNN BPTT + Differentiable 4x4 Multi-Head TarMAC Attention!
        Keeps all 4 squadmates grouped in `[L, M_s, 4, ...]` so attention gradients flow end-to-end
        across every teammate's GRU-256 hidden state and encoder!
        """
        L, M_s, A, _ = obs_seq.shape
        M = M_s * A

        norm_obs_flat = self.actor.normalize_obs(obs_seq.reshape(L * M, NN_V4_INPUT_SIZE))
        team_norm_flat = self.actor.normalize_obs(team_obs_seq.reshape(L * M, NN_V4_INPUT_SIZE))

        a_enc_seq = F.silu(self.actor.enc_ln(self.actor.enc_fc(norm_obs_flat))).reshape(L, M, NN_V4_ENCODER_SIZE)
        c_in_flat = torch.cat([norm_obs_flat, team_norm_flat, priv_seq.reshape(L * M, SQUAD_PRIV_SIZE)], dim=-1)
        c_enc_seq = F.silu(self.critic_ln(self.critic_enc(c_in_flat))).reshape(L, M, NN_V4_ENCODER_SIZE)

        ha_seq = run_reset_aware_fused_gru(
            self.actor.gru, a_enc_seq, ha0.reshape(M, NN_V4_GRU_HIDDEN_SIZE), ep_start_seq.reshape(L, M)
        )
        hc_seq = run_reset_aware_fused_gru(
            self.critic_gru, c_enc_seq, hc0.reshape(M, NN_V4_GRU_HIDDEN_SIZE), ep_start_seq.reshape(L, M)
        )

        # Differentiable 4x4 TarMAC Squad Attention over [L, M_s, 4, 256]!
        ha_sq = ha_seq.view(L, M_s, A, NN_V4_GRU_HIDDEN_SIZE)
        fused_sq, mean_attn = self.actor.tarmac_fuse(ha_sq)
        logits = self.actor._head(fused_sq)  # [L, M_s, 4, 16]
        c_feat = F.silu(self.critic_head_ln(self.critic_head(hc_seq.view(L, M_s, A, NN_V4_GRU_HIDDEN_SIZE))))

        # CRITICAL: Always compute probability distributions, log_probs, entropy & PopArt in strict float32!
        # (bfloat16 7-bit mantissa injects +/-6-12% fake ratio noise when summing 16 log_probs!)
        with torch.amp.autocast("cuda", enabled=False):
            logits_f = logits.float()
            act_f = act_seq.float()
            c_feat_f = c_feat.float()
            mean_attn_f = mean_attn.float()

            move_mean = torch.tanh(logits_f[:, :, :, :4])
            disc_logits = logits_f[:, :, :, DISC_START:DISC_END]
            std_vec = self._clamped_std().detach() if detach_std else self._clamped_std()
            cont_std = std_vec.view(1, 1, 1, 4).expand_as(move_mean)

            cont_dist = torch.distributions.Normal(move_mean, cont_std)
            disc_dist = torch.distributions.Bernoulli(logits=disc_logits)

            # Mask discrete actions for downed/bled-out agents AND action #15 to alive & field_charge >= 0.999!
            alive_ag = (obs_seq[:, :, :, 118] < 0.5).float().unsqueeze(-1)
            field_rdy = ((obs_seq[:, :, :, 116] >= 0.999) & (obs_seq[:, :, :, 118] < 0.5)).float().unsqueeze(-1)
            disc_lp = disc_dist.log_prob(act_f[:, :, :, DISC_START:DISC_END])
            disc_ent = disc_dist.entropy()
            disc_lp = torch.cat([disc_lp[:, :, :, :11] * alive_ag, disc_lp[:, :, :, 11:12] * field_rdy], dim=-1)
            disc_ent = torch.cat([disc_ent[:, :, :, :11] * alive_ag, disc_ent[:, :, :, 11:12] * field_rdy], dim=-1)

            log_prob = cont_dist.log_prob(act_f[:, :, :, :4]).sum(dim=-1) + disc_lp.sum(dim=-1)
            entropy = cont_dist.entropy().sum(dim=-1) + disc_ent.sum(dim=-1)

            v_ext_norm = self.critic_popart_ext.forward_normalized(c_feat_f)
            v_ext_denorm = v_ext_norm * self.critic_popart_ext.sigma + self.critic_popart_ext.mu
            v_int_norm = self.critic_popart_int.forward_normalized(c_feat_f)
            v_int_denorm = v_int_norm * self.critic_popart_int.sigma + self.critic_popart_int.mu
        return log_prob, entropy, v_ext_norm, v_ext_denorm, v_int_norm, v_int_denorm, mean_attn_f


class SILEliteBuffer:
    """
    Squad-Grouped Self-Imitation Learning (SIL) GPU Elite Trajectory Buffer!
    Stores complete 4-operator squad sequence chunks `[L, cap_squads, 4, ...]` in float16 on GPU
    so SIL replay backpropagates directly through Differentiable 4x4 TarMAC Squad Attention!
    """

    def __init__(self, capacity_squads: int, chunk_len: int, device: torch.device) -> None:
        self.capacity = int(capacity_squads)
        self.L = int(chunk_len)
        self.A = SQUAD_SIZE
        self.device = device
        self.size = 0

        self.obs = torch.zeros((self.L, self.capacity, self.A, NN_V4_INPUT_SIZE), dtype=torch.float16, device=device)
        self.team_obs = torch.zeros((self.L, self.capacity, self.A, NN_V4_INPUT_SIZE), dtype=torch.float16, device=device)
        self.priv = torch.zeros((self.L, self.capacity, self.A, SQUAD_PRIV_SIZE), dtype=torch.float16, device=device)
        self.act = torch.zeros((self.L, self.capacity, self.A, NN_V4_OUTPUT_SIZE), dtype=torch.float16, device=device)
        self.ret = torch.zeros((self.L, self.capacity, self.A), dtype=torch.float32, device=device)
        self.ha0 = torch.zeros((self.capacity, self.A, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float16, device=device)
        self.hc0 = torch.zeros((self.capacity, self.A, NN_V4_GRU_HIDDEN_SIZE), dtype=torch.float16, device=device)
        self.ep_start = torch.zeros((self.L, self.capacity, self.A), dtype=torch.float16, device=device)
        self.priority = torch.full((self.capacity,), -1e9, dtype=torch.float32, device=device)

    def clear(self) -> None:
        self.size = 0
        self.priority.fill_(-1e9)

    @torch.no_grad()
    def add_top_squad_chunks(
        self,
        c_obs: torch.Tensor,
        c_team_obs: torch.Tensor,
        c_priv: torch.Tensor,
        c_act: torch.Tensor,
        c_ret: torch.Tensor,
        c_ha0: torch.Tensor,
        c_hc0: torch.Tensor,
        c_ep_start: torch.Tensor,
        squad_scores: torch.Tensor,
        k_insert: int = 24,
    ) -> int:
        S_c = squad_scores.shape[0]
        k = min(k_insert, S_c, self.capacity)
        if k <= 0:
            return 0

        top_vals, top_idx = torch.topk(squad_scores, k=k, largest=True)
        valid = top_vals > 0.25
        if not valid.any():
            return 0
        top_vals = top_vals[valid]
        top_idx = top_idx[valid]
        m = int(top_idx.numel())

        if self.size > 0:
            self.priority[: self.size].mul_(0.985)

        if self.size + m <= self.capacity:
            dst = torch.arange(self.size, self.size + m, device=self.device)
            self.size += m
        else:
            _, low_slots = torch.topk(self.priority, k=m, largest=False)
            better = top_vals > self.priority[low_slots]
            if not better.any():
                return 0
            dst = low_slots[better]
            top_idx = top_idx[better]
            top_vals = top_vals[better]
            m = int(dst.numel())
            # Fix tail-slot leak: ensure self.size always covers all populated slots!
            self.size = min(self.capacity, max(self.size, int(dst.max().item()) + 1))

        self.obs[:, dst] = c_obs[:, top_idx].to(torch.float16)
        self.team_obs[:, dst] = c_team_obs[:, top_idx].to(torch.float16)
        self.priv[:, dst] = c_priv[:, top_idx].to(torch.float16)
        self.act[:, dst] = c_act[:, top_idx].to(torch.float16)
        self.ret[:, dst] = c_ret[:, top_idx]
        self.ha0[dst] = c_ha0[top_idx].to(torch.float16)
        self.hc0[dst] = c_hc0[top_idx].to(torch.float16)
        self.ep_start[:, dst] = c_ep_start[:, top_idx].to(torch.float16)
        self.priority[dst] = top_vals
        return m

    def sample(self, batch_squads: int) -> tuple[torch.Tensor, ...]:
        n = min(batch_squads, self.size)
        # Rank-based prioritization prevents single +500 win chunks from monopolizing 99% of SIL batches!
        order = torch.argsort(self.priority[: self.size], descending=True)
        ranks = torch.arange(self.size, dtype=torch.float32, device=self.device)
        rank_weights = (ranks + 4.0).pow(-0.7)
        probs = torch.empty(self.size, dtype=torch.float32, device=self.device)
        probs[order] = rank_weights
        probs = probs / probs.sum().clamp(min=1e-8)
        idx = torch.multinomial(probs, num_samples=n, replacement=(self.size < batch_squads))
        return (
            self.obs[:, idx].float(),
            self.team_obs[:, idx].float(),
            self.priv[:, idx].float(),
            self.act[:, idx].float(),
            self.ret[:, idx],
            self.ha0[idx].float(),
            self.hc0[idx].float(),
            self.ep_start[:, idx].float(),
        )


def write_trained_brains_v4_ts(ts_path: str | Path, bundle: dict[str, Any]) -> None:
    header = (
        "// Auto-generated by Project Lazarus v4 GPU CTDE MAPPO + TarMAC 4x4 Squad Attention + SIL + NGU + Go-Explore\n"
        "// 539,728-parameter GRU-256 + TarMAC 4-AI Squad policy checkpoints stored as compact IEEE-754 Float16 base64.\n"
        "import type { TrainedBrainBundle } from './types';\n\n"
        "export const TRAINED_BRAINS: TrainedBrainBundle = "
    )
    body = json.dumps(bundle, indent=2)
    Path(ts_path).write_text(header + body + ";\n", encoding="utf-8")
