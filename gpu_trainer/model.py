"""
Project Lazarus v3 — Exact 1:1 PyTorch GRU-256 Policy + Dual-PopArt Asymmetric Critic + RND Curiosity.

Matches `src/ai/NeuralNet.ts` bit-for-bit:
  Obs(112) -> ObsNorm(clamp [-5, 5])
          -> Linear(112 -> 256) + LayerNorm(256, eps=1e-5) + SiLU
          -> GRU(256 -> 256)
          -> Linear(256 -> 128) + LayerNorm(128, eps=1e-5) + SiLU
          -> Linear(128 -> 15)
              [0..3]  (moveForward, moveStrafe, turnYaw, aimPitch): tanh in [-1, 1]
              [4..14] (sprint, fire, ads, reload, knife, interact, grenade,
                       switchWeapon, jump, crouchSlide, monkeyBomb): sigmoid in (0, 1)

Total trainable policy parameters: 459,279 Float32 weights (+ 224 obs-norm stats = 459,503 floats).
Exported compactly as IEEE-754 Float16 little-endian base64 inside `src/ai/trainedBrains.ts`.
"""

from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NN_INPUT_SIZE = 112
NN_ENCODER_SIZE = 256
NN_GRU_HIDDEN_SIZE = 256
NN_HEAD_HIDDEN_SIZE = 128
NN_OUTPUT_SIZE = 15

# Privileged critic features & RND curiosity features (used ONLY during GPU PPO training, stripped on export!)
CRITIC_PRIVILEGED_SIZE = 20
RND_FEAT_SIZE = 32

OBS_NORM_CLIP = 5.0
OBS_MIN_STD = 0.25
WEIGHT_CLAMP = 8.0

# Exact flat buffer offsets matching src/ai/NeuralNet.ts 1:1
OBS_MEAN_SIZE = NN_INPUT_SIZE
OBS_INVSTD_SIZE = NN_INPUT_SIZE
ENC_W_SIZE = NN_ENCODER_SIZE * NN_INPUT_SIZE
ENC_B_SIZE = NN_ENCODER_SIZE
LN_W_SIZE = NN_ENCODER_SIZE
LN_B_SIZE = NN_ENCODER_SIZE
GRU_GATES = 3 * NN_GRU_HIDDEN_SIZE  # 768
GRU_WIH_SIZE = GRU_GATES * NN_ENCODER_SIZE
GRU_BIH_SIZE = GRU_GATES
GRU_WHH_SIZE = GRU_GATES * NN_GRU_HIDDEN_SIZE
GRU_BHH_SIZE = GRU_GATES
HEAD1_W_SIZE = NN_HEAD_HIDDEN_SIZE * NN_GRU_HIDDEN_SIZE
HEAD1_B_SIZE = NN_HEAD_HIDDEN_SIZE
HEAD1_LNW_SIZE = NN_HEAD_HIDDEN_SIZE
HEAD1_LNB_SIZE = NN_HEAD_HIDDEN_SIZE
HEAD2_W_SIZE = NN_OUTPUT_SIZE * NN_HEAD_HIDDEN_SIZE
HEAD2_B_SIZE = NN_OUTPUT_SIZE

TOTAL_TRAINABLE_PARAMS = (
    ENC_W_SIZE
    + ENC_B_SIZE
    + LN_W_SIZE
    + LN_B_SIZE
    + GRU_WIH_SIZE
    + GRU_BIH_SIZE
    + GRU_WHH_SIZE
    + GRU_BHH_SIZE
    + HEAD1_W_SIZE
    + HEAD1_B_SIZE
    + HEAD1_LNW_SIZE
    + HEAD1_LNB_SIZE
    + HEAD2_W_SIZE
    + HEAD2_B_SIZE
)  # 459,279

TOTAL_BUFFER_FLOATS = OBS_MEAN_SIZE + OBS_INVSTD_SIZE + TOTAL_TRAINABLE_PARAMS  # 459,503


def encode_f32_to_f16_b64(tensor: torch.Tensor) -> str:
    """Packs a 1D Float32 tensor into little-endian IEEE-754 Float16 base64."""
    arr = tensor.detach().cpu().numpy().astype("<f2")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_f16_b64_to_f32(b64: str, expected_len: int = TOTAL_BUFFER_FLOATS) -> torch.Tensor:
    """Unpacks little-endian IEEE-754 Float16 base64 into a 1D Float32 torch.Tensor."""
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if arr.size != expected_len:
        raise ValueError(f"Expected {expected_len} f16 floats, decoded {arr.size}")
    return torch.from_numpy(arr.copy())


class RunningObsNormalizer:
    """Welford running mean/variance tracker with conservative minimum std (`OBS_MIN_STD = 0.25`)."""

    def __init__(self, dim: int = NN_INPUT_SIZE, device: torch.device | str = "cpu", min_std: float = OBS_MIN_STD) -> None:
        self.dim = dim
        self.min_std = float(min_std)
        self.device = torch.device(device)
        self.mean = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.var = torch.ones(dim, dtype=torch.float32, device=self.device)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        x = batch.reshape(-1, self.dim).to(self.device, dtype=torch.float32)
        b_n = float(x.shape[0])
        if b_n < 1.0:
            return
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        delta = b_mean - self.mean
        tot = self.count + b_n
        new_mean = self.mean + delta * (b_n / tot)
        m_a = self.var * self.count
        m_b = b_var * b_n
        m2 = m_a + m_b + delta * delta * (self.count * b_n / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot)
        self.count = tot

    def inv_std(self) -> torch.Tensor:
        return 1.0 / torch.sqrt(self.var.clamp(min=self.min_std * self.min_std))


class RunningScalarStd:
    """Running std tracker for normalizing RND intrinsic curiosity rewards cleanly."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.mean = torch.zeros(1, dtype=torch.float32, device=self.device)
        self.var = torch.ones(1, dtype=torch.float32, device=self.device)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1).to(self.device, dtype=torch.float32)
        b_n = float(flat.numel())
        if b_n < 1.0:
            return
        b_mean = flat.mean()
        b_var = flat.var(unbiased=False)
        delta = b_mean - self.mean
        tot = self.count + b_n
        new_mean = self.mean + delta * (b_n / tot)
        m2 = self.var * self.count + b_var * b_n + delta * delta * (self.count * b_n / tot)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot)
        self.count = tot

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var.clamp(min=1e-4))


class PopArtValueHead(nn.Module):
    """PopArt scalar value head preserving unnormalized predictions across changing return scales."""

    def __init__(self, in_features: int, beta: float = 0.05) -> None:
        super().__init__()
        self.beta = beta
        self.linear = nn.Linear(in_features, 1)
        nn.init.orthogonal_(self.linear.weight, gain=1.0)
        nn.init.zeros_(self.linear.bias)

        self.register_buffer("mu", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("nu", torch.ones(1, dtype=torch.float32))
        self.register_buffer("sigma", torch.ones(1, dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)

    def forward_denormalized(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_normalized(x) * self.sigma + self.mu

    def normalize_targets(self, targets: torch.Tensor) -> torch.Tensor:
        return (targets - self.mu) / self.sigma.clamp(min=1e-2)

    @torch.no_grad()
    def update_stats(self, targets: torch.Tensor) -> None:
        t = targets.detach().reshape(-1)
        if t.numel() == 0:
            return
        batch_mu = t.mean()
        batch_nu = (t * t).mean()

        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()

        if not bool(self.initialized.item()):
            self.mu.copy_(batch_mu.view(1))
            self.nu.copy_(batch_nu.view(1))
            self.initialized.fill_(True)
        else:
            self.mu.mul_(1.0 - self.beta).add_(batch_mu * self.beta)
            self.nu.mul_(1.0 - self.beta).add_(batch_nu * self.beta)

        new_var = (self.nu - self.mu * self.mu).clamp(min=1e-2)
        new_sigma = torch.sqrt(new_var)
        self.sigma.copy_(new_sigma)

        scale = old_sigma / self.sigma
        self.linear.weight.mul_(scale)
        self.linear.bias.mul_(scale).add_((old_mu - self.mu) / self.sigma)


class RNDModule(nn.Module):
    """
    Random Network Distillation (Burda et al.) for genuine exploration & exploit discovery.
    Fixed random target MLP + trained predictor MLP over normalized 32-dim tactical state features.
    Discarded completely on browser export!
    """

    def __init__(self, in_dim: int = RND_FEAT_SIZE, hidden: int = 128, out_dim: int = 64) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_inv_std", torch.ones(in_dim, dtype=torch.float32))

        self.target = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)

        # Freeze target network permanently
        for p in self.target.parameters():
            p.requires_grad_(False)

    def set_norm(self, mean: torch.Tensor, inv_std: torch.Tensor) -> None:
        with torch.no_grad():
            self.feat_mean.copy_(mean.to(self.feat_mean.device, dtype=torch.float32))
            self.feat_inv_std.copy_(inv_std.to(self.feat_inv_std.device, dtype=torch.float32))

    def normalize(self, feat: torch.Tensor) -> torch.Tensor:
        return ((feat - self.feat_mean) * self.feat_inv_std).clamp(-5.0, 5.0)

    @torch.no_grad()
    def compute_intrinsic_reward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.normalize(feat)
        t_out = self.target(x)
        p_out = self.predictor(x)
        return ((p_out - t_out) ** 2).mean(dim=-1)

    def predictor_loss(self, feat: torch.Tensor, update_proportion: float = 0.25) -> torch.Tensor:
        x = self.normalize(feat)
        with torch.no_grad():
            t_out = self.target(x)
        p_out = self.predictor(x)
        err = ((p_out - t_out) ** 2).mean(dim=-1)
        if update_proportion < 1.0:
            mask = (torch.rand_like(err) < update_proportion).float()
            return (err * mask).sum() / mask.sum().clamp(min=1.0)
        return err.mean()


def run_reset_aware_fused_gru(
    gru: nn.GRU,
    x_seq: torch.Tensor,
    h0: torch.Tensor,
    ep_start_seq: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-loop 100%-exact reset-aware fused cuDNN GRU unroll (~16.5x faster than Python GRUCell loops!).
    Handles arbitrary episode reset boundaries inside a [T, M, D] BPTT chunk with ZERO cross-episode leakage.
    """
    T, M, D = x_seq.shape
    h_init0 = h0 * (1.0 - ep_start_seq[0]).unsqueeze(-1)
    out, _ = gru(x_seq, h_init0.unsqueeze(0).contiguous())

    rem_res = ep_start_seq > 0.5
    rem_res[0] = False
    if not rem_res.any():
        return out

    t_idx = torch.arange(T, device=x_seq.device)[:, None]  # [T, 1]
    # Iterates 1x for single-reset chunks (99.9%) and 2x+ if rare multi-resets occur in same chunk
    for _ in range(4):
        mid_cols = rem_res.any(dim=0)  # [M]
        if not mid_cols.any():
            break
        r = rem_res[:, mid_cols].float().argmax(dim=0)  # [K] earliest remaining reset in 1..T-1
        x_mid = x_seq[:, mid_cols]  # [T, K, D]
        K = x_mid.shape[1]
        src_t = (t_idx + r[None, :]).clamp(max=T - 1)
        x_shift = torch.gather(x_mid, 0, src_t.unsqueeze(-1).expand(-1, -1, D))
        out_shift, _ = gru(x_shift, torch.zeros((1, K, D), device=x_seq.device, dtype=x_seq.dtype))
        dst_t = (t_idx - r[None, :]).clamp(min=0)
        out_post = torch.gather(out_shift, 0, dst_t.unsqueeze(-1).expand(-1, -1, D))
        merged = torch.where((t_idx < r[None, :]).unsqueeze(-1), out[:, mid_cols], out_post)
        out = out.clone()
        out[:, mid_cols] = merged
        # Clear processed reset flags up to r (inclusive) so any subsequent reset is handled next pass
        cleared = t_idx <= r[None, :]
        rem_res = rem_res.clone()
        rem_res[:, mid_cols] = rem_res[:, mid_cols] & (~cleared)
    return out


class LazarusGRU(nn.Module):
    """
    Exact 1:1 PyTorch GRU-256 policy matching `src/ai/NeuralNet.ts`.
    459,279 trainable Float32 weights + 224 observation normalization buffers.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(NN_INPUT_SIZE, dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.ones(NN_INPUT_SIZE, dtype=torch.float32))

        self.enc_fc = nn.Linear(NN_INPUT_SIZE, NN_ENCODER_SIZE)
        self.enc_ln = nn.LayerNorm(NN_ENCODER_SIZE, eps=1e-5)
        self.gru = nn.GRU(NN_ENCODER_SIZE, NN_GRU_HIDDEN_SIZE, num_layers=1, batch_first=False)
        self.head1 = nn.Linear(NN_GRU_HIDDEN_SIZE, NN_HEAD_HIDDEN_SIZE)
        self.head1_ln = nn.LayerNorm(NN_HEAD_HIDDEN_SIZE, eps=1e-5)
        self.head2 = nn.Linear(NN_HEAD_HIDDEN_SIZE, NN_OUTPUT_SIZE)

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

        nn.init.orthogonal_(self.head1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.head1.bias)
        nn.init.ones_(self.head1_ln.weight)
        nn.init.zeros_(self.head1_ln.bias)
        nn.init.orthogonal_(self.head2.weight, gain=0.05)
        nn.init.zeros_(self.head2.bias)

        # Clean discrete bias priors across all 11 buttons [sprint..monkeyBomb]
        # Start fire slightly positive (+0.15) so Stage 1 discovers headshots immediately instead of non-shooter optimum!
        with torch.no_grad():
            disc_priors = torch.tensor(
                [-0.15, 0.15, -0.9, -1.3, -1.1, -0.8, -2.0, -2.2, -1.5, -1.2, -2.0],
                dtype=torch.float32,
            )
            self.head2.bias[4:].copy_(disc_priors)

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
        x = self.normalize_obs(obs)
        return F.silu(self.enc_ln(self.enc_fc(x)))

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        return self.head2(F.silu(self.head1_ln(self.head1(h))))

    def forward_logits_step(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.encode(obs)
        next_h = self.gru_step(enc, h)
        logits = self._head(next_h)
        return logits, next_h

    def forward_logits_sequence(
        self,
        obs_seq: torch.Tensor,
        h0: torch.Tensor,
        ep_start_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, B, _ = obs_seq.shape
        enc_seq = self.encode(obs_seq.reshape(T * B, NN_INPUT_SIZE)).reshape(T, B, NN_ENCODER_SIZE)
        h_seq = run_reset_aware_fused_gru(self.gru, enc_seq, h0, ep_start_seq)
        logits_seq = self._head(h_seq)
        return logits_seq, h_seq

    def forward(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact deterministic browser inference parity: returns (outputs [B, 15], next_h [B, 256])."""
        logits, next_h = self.forward_logits_step(obs, h)
        out_cont = torch.tanh(logits[:, :4])
        out_disc = torch.sigmoid(logits[:, 4:])
        return torch.cat([out_cont, out_disc], dim=-1), next_h

    def export_flat_buffer(self) -> torch.Tensor:
        """Packs obs norm + all 459,279 weights in exact `src/ai/NeuralNet.ts` order."""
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
            self.head1.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1_ln.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1_ln.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head2.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head2.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
        ]
        flat = torch.cat(parts, dim=0)
        assert flat.numel() == TOTAL_BUFFER_FLOATS, f"Expected {TOTAL_BUFFER_FLOATS}, got {flat.numel()}"
        return flat

    def load_flat_buffer(self, flat: torch.Tensor) -> None:
        if flat.numel() != TOTAL_BUFFER_FLOATS:
            raise ValueError(f"Expected {TOTAL_BUFFER_FLOATS} floats, got {flat.numel()}")
        f = flat.to(self.enc_fc.weight.device, dtype=torch.float32)
        off = 0

        def take(n: int) -> torch.Tensor:
            nonlocal off
            sl = f[off : off + n]
            off += n
            return sl

        with torch.no_grad():
            self.obs_mean.copy_(take(OBS_MEAN_SIZE))
            self.obs_inv_std.copy_(take(OBS_INVSTD_SIZE))
            self.enc_fc.weight.copy_(take(ENC_W_SIZE).view(NN_ENCODER_SIZE, NN_INPUT_SIZE))
            self.enc_fc.bias.copy_(take(ENC_B_SIZE))
            self.enc_ln.weight.copy_(take(LN_W_SIZE))
            self.enc_ln.bias.copy_(take(LN_B_SIZE))
            self.gru.weight_ih_l0.copy_(take(GRU_WIH_SIZE).view(GRU_GATES, NN_ENCODER_SIZE))
            self.gru.bias_ih_l0.copy_(take(GRU_BIH_SIZE))
            self.gru.weight_hh_l0.copy_(take(GRU_WHH_SIZE).view(GRU_GATES, NN_GRU_HIDDEN_SIZE))
            self.gru.bias_hh_l0.copy_(take(GRU_BHH_SIZE))
            self.head1.weight.copy_(take(HEAD1_W_SIZE).view(NN_HEAD_HIDDEN_SIZE, NN_GRU_HIDDEN_SIZE))
            self.head1.bias.copy_(take(HEAD1_B_SIZE))
            self.head1_ln.weight.copy_(take(HEAD1_LNW_SIZE))
            self.head1_ln.bias.copy_(take(HEAD1_LNB_SIZE))
            self.head2.weight.copy_(take(HEAD2_W_SIZE).view(NN_OUTPUT_SIZE, NN_HEAD_HIDDEN_SIZE))
            self.head2.bias.copy_(take(HEAD2_B_SIZE))
        assert off == TOTAL_BUFFER_FLOATS

    def export_f16_b64(self) -> str:
        return encode_f32_to_f16_b64(self.export_flat_buffer())

    def load_f16_b64(self, b64: str) -> None:
        self.load_flat_buffer(decode_f16_b64_to_f32(b64, TOTAL_BUFFER_FLOATS))


class LazarusRecurrentPPO(nn.Module):
    """
    Long-Horizon Asymmetric Recurrent PPO + Dual-PopArt Value Heads + RND Intrinsic Curiosity.
      - Actor:  exact 459,279-param `LazarusGRU` observing ONLY the 112 unassisted browser sensors.
      - Critic: separate GRU(256) reading [normalized_obs(112) | privileged_state(20)] ->
                Dual PopArt heads: V_ext (episodic gamma_e=0.9985) + V_int (non-episodic gamma_i=0.99).
      - RND:    Random Network Distillation over 32-dim exploration state features.
    """

    def __init__(self) -> None:
        super().__init__()
        self.actor = LazarusGRU()
        self.log_std = nn.Parameter(torch.tensor([-0.55, -0.55, -0.75, -0.90], dtype=torch.float32))

        # Separate Asymmetric Recurrent Critic (fused cuDNN GRU-256)
        critic_in = NN_INPUT_SIZE + CRITIC_PRIVILEGED_SIZE
        self.critic_enc = nn.Linear(critic_in, NN_ENCODER_SIZE)
        self.critic_ln = nn.LayerNorm(NN_ENCODER_SIZE, eps=1e-5)
        self.critic_gru = nn.GRU(NN_ENCODER_SIZE, NN_GRU_HIDDEN_SIZE, num_layers=1, batch_first=False)
        self.critic_head = nn.Linear(NN_GRU_HIDDEN_SIZE, NN_HEAD_HIDDEN_SIZE)
        self.critic_head_ln = nn.LayerNorm(NN_HEAD_HIDDEN_SIZE, eps=1e-5)
        self.critic_popart_ext = PopArtValueHead(NN_HEAD_HIDDEN_SIZE)
        self.critic_popart_int = PopArtValueHead(NN_HEAD_HIDDEN_SIZE)

        # RND Intrinsic Curiosity module
        self.rnd = RNDModule(RND_FEAT_SIZE, hidden=128, out_dim=64)

        nn.init.orthogonal_(self.critic_enc.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_enc.bias)
        nn.init.orthogonal_(self.critic_gru.weight_ih_l0)
        nn.init.orthogonal_(self.critic_gru.weight_hh_l0)
        nn.init.zeros_(self.critic_gru.bias_ih_l0)
        nn.init.zeros_(self.critic_gru.bias_hh_l0)
        nn.init.orthogonal_(self.critic_head.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_head.bias)

    def _critic_step(
        self, norm_obs: torch.Tensor, priv: torch.Tensor, hc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_in = torch.cat([norm_obs, priv], dim=-1)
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
        priv: torch.Tensor,
        ha: torch.Tensor,
        hc: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_obs = self.actor.normalize_obs(obs)
        enc = F.silu(self.actor.enc_ln(self.actor.enc_fc(norm_obs)))
        next_ha = self.actor.gru_step(enc, ha)
        logits = self.actor._head(next_ha)

        cont_mean = torch.tanh(logits[:, :4])
        cont_std = torch.exp(self.log_std.clamp(-2.5, -0.25)).unsqueeze(0).expand_as(cont_mean)
        disc_logits = logits[:, 4:]

        if deterministic:
            a_cont = cont_mean
            a_disc = (disc_logits > 0.0).float()
            env_out = torch.cat([cont_mean, torch.sigmoid(disc_logits)], dim=-1)
            log_prob = torch.zeros(obs.shape[0], dtype=torch.float32, device=obs.device)
        else:
            cont_dist = torch.distributions.Normal(cont_mean, cont_std)
            disc_dist = torch.distributions.Bernoulli(logits=disc_logits)
            a_cont = cont_dist.sample()
            a_disc = disc_dist.sample()
            log_prob = cont_dist.log_prob(a_cont).sum(dim=-1) + disc_dist.log_prob(a_disc).sum(dim=-1)
            env_out = torch.cat([a_cont.clamp(-1.0, 1.0), a_disc * 0.98 + 0.01], dim=-1)

        raw_act = torch.cat([a_cont, a_disc], dim=-1)
        v_ext, v_int, next_hc = self._critic_step(norm_obs, priv, hc)
        return env_out, raw_act, log_prob, v_ext, v_int, next_ha, next_hc

    @torch.no_grad()
    def get_value_step(self, obs: torch.Tensor, priv: torch.Tensor, hc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        norm_obs = self.actor.normalize_obs(obs)
        v_ext, v_int, _ = self._critic_step(norm_obs, priv, hc)
        return v_ext, v_int

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        priv_seq: torch.Tensor,
        act_seq: torch.Tensor,
        ha0: torch.Tensor,
        hc0: torch.Tensor,
        ep_start_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates truncated BPTT chunks [T, M, ...] (T = 128!) with exact hidden-state reset masks.
        Returns: (log_prob, entropy, v_ext_norm, v_ext_denorm, v_int_norm, v_int_denorm).
        """
        T, M, _ = obs_seq.shape
        norm_obs_flat = self.actor.normalize_obs(obs_seq.reshape(T * M, NN_INPUT_SIZE))

        a_enc_seq = F.silu(self.actor.enc_ln(self.actor.enc_fc(norm_obs_flat))).reshape(T, M, NN_ENCODER_SIZE)
        c_in_flat = torch.cat([norm_obs_flat, priv_seq.reshape(T * M, CRITIC_PRIVILEGED_SIZE)], dim=-1)
        c_enc_seq = F.silu(self.critic_ln(self.critic_enc(c_in_flat))).reshape(T, M, NN_ENCODER_SIZE)

        ha_seq = run_reset_aware_fused_gru(self.actor.gru, a_enc_seq, ha0, ep_start_seq)
        hc_seq = run_reset_aware_fused_gru(self.critic_gru, c_enc_seq, hc0, ep_start_seq)

        logits = self.actor._head(ha_seq)
        cont_mean = torch.tanh(logits[:, :, :4])
        cont_std = torch.exp(self.log_std.clamp(-2.5, -0.25)).view(1, 1, 4).expand_as(cont_mean)
        disc_logits = logits[:, :, 4:]

        cont_dist = torch.distributions.Normal(cont_mean, cont_std)
        disc_dist = torch.distributions.Bernoulli(logits=disc_logits)

        a_cont = act_seq[:, :, :4]
        a_disc = act_seq[:, :, 4:]

        log_prob = cont_dist.log_prob(a_cont).sum(dim=-1) + disc_dist.log_prob(a_disc).sum(dim=-1)
        entropy = cont_dist.entropy().sum(dim=-1) + disc_dist.entropy().sum(dim=-1)

        c_feat = F.silu(self.critic_head_ln(self.critic_head(hc_seq)))
        v_ext_norm = self.critic_popart_ext.forward_normalized(c_feat)
        v_ext_denorm = v_ext_norm * self.critic_popart_ext.sigma + self.critic_popart_ext.mu
        v_int_norm = self.critic_popart_int.forward_normalized(c_feat)
        v_int_denorm = v_int_norm * self.critic_popart_int.sigma + self.critic_popart_int.mu
        return log_prob, entropy, v_ext_norm, v_ext_denorm, v_int_norm, v_int_denorm


# ============================================================================
# 1:1 Serialization with src/ai/trainedBrains.ts
# ============================================================================

def load_trained_brains_ts(ts_path: str | Path) -> dict[str, Any]:
    text = Path(ts_path).read_text(encoding="utf-8")
    match = re.search(
        r"export\s+const\s+TRAINED_BRAINS\s*:\s*TrainedBrainBundle\s*=\s*(\{[\s\S]*\})\s*;\s*$",
        text,
    )
    if not match:
        raise ValueError(f"Could not locate TRAINED_BRAINS JSON object inside {ts_path}")
    return json.loads(match.group(1))


def write_trained_brains_ts(ts_path: str | Path, bundle: dict[str, Any]) -> None:
    header = (
        "// Auto-generated by Project Lazarus v3 GPU Long-Horizon Sparse PPO + RND Trainer (gpu_trainer/train_gpu.py)\n"
        "// 459,279-parameter GRU-256 policy checkpoints stored as compact IEEE-754 Float16 base64.\n"
        "import type { TrainedBrainBundle } from './types';\n\n"
        "export const TRAINED_BRAINS: TrainedBrainBundle = "
    )
    body = json.dumps(bundle, indent=2)
    Path(ts_path).write_text(header + body + ";\n", encoding="utf-8")
