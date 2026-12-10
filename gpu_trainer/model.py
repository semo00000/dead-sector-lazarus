"""
Project Lazarus v2 — Exact 1:1 PyTorch GRU Recurrent Policy & Asymmetric PPO Actor-Critic.

Matches `src/ai/NeuralNet.ts` bit-for-bit:
  Obs(64) -> ObsNorm(clamp [-5, 5])
         -> Linear(64 -> 128) + LayerNorm(128, eps=1e-5) + SiLU
         -> GRU(128 -> 128)
         -> Linear(128 -> 64) + SiLU
         -> Linear(64 -> 12)
             [0..3] (moveForward, moveStrafe, turnYaw, aimPitch): tanh in [-1, 1]
             [4..11] (sprint, fire, ads, reload, knife, interact, grenade, switchWeapon): sigmoid in (0, 1)

Total trainable policy parameters: 116,684 Float32 weights (+ 128 obs-norm stats = 116,812 floats).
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

NN_INPUT_SIZE = 64
NN_ENCODER_SIZE = 128
NN_GRU_HIDDEN_SIZE = 128
NN_HEAD_HIDDEN_SIZE = 64
NN_OUTPUT_SIZE = 12

# Privileged critic features (used ONLY during GPU PPO training, stripped on export!)
CRITIC_PRIVILEGED_SIZE = 16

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
GRU_GATES = 3 * NN_GRU_HIDDEN_SIZE
GRU_WIH_SIZE = GRU_GATES * NN_ENCODER_SIZE
GRU_BIH_SIZE = GRU_GATES
GRU_WHH_SIZE = GRU_GATES * NN_GRU_HIDDEN_SIZE
GRU_BHH_SIZE = GRU_GATES
HEAD1_W_SIZE = NN_HEAD_HIDDEN_SIZE * NN_GRU_HIDDEN_SIZE
HEAD1_B_SIZE = NN_HEAD_HIDDEN_SIZE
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
    + HEAD2_W_SIZE
    + HEAD2_B_SIZE
)  # 116,684

TOTAL_BUFFER_FLOATS = OBS_MEAN_SIZE + OBS_INVSTD_SIZE + TOTAL_TRAINABLE_PARAMS  # 116,812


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
    """
    Welford running mean/variance tracker for observations.
    Uses a conservative minimum std (`OBS_MIN_STD = 0.25`) so binary flags that
    only activate in later curriculum stages (e.g. powerOn, hasJugg) never explode.
    """

    def __init__(self, dim: int = NN_INPUT_SIZE, device: torch.device | str = "cpu") -> None:
        self.dim = dim
        self.device = torch.device(device)
        self.mean = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.var = torch.ones(dim, dtype=torch.float32, device=self.device)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        # batch: [..., dim]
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
        return 1.0 / torch.sqrt(self.var.clamp(min=OBS_MIN_STD * OBS_MIN_STD))


class PopArtValueHead(nn.Module):
    """
    PopArt (Preserving Outputs Precisely while Adaptively Rescaling Targets) scalar value head.
    Keeps critic targets well-conditioned across curriculum stages without destabilizing
    unnormalized value predictions when reward scale shifts!
    """

    def __init__(self, in_features: int, beta: float = 0.003) -> None:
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

        # Preserve unnormalized output: W_new * new_sigma + b_new * new_sigma + new_mu == W_old * old_sigma + b_old * old_sigma + old_mu
        scale = old_sigma / self.sigma
        self.linear.weight.mul_(scale)
        self.linear.bias.mul_(scale).add_((old_mu - self.mu) / self.sigma)


class LazarusGRU(nn.Module):
    """
    Exact 1:1 PyTorch GRU policy matching `src/ai/NeuralNet.ts`.
    116,684 trainable Float32 weights + 128 observation normalization buffers.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(NN_INPUT_SIZE, dtype=torch.float32))
        self.register_buffer("obs_inv_std", torch.ones(NN_INPUT_SIZE, dtype=torch.float32))

        self.enc_fc = nn.Linear(NN_INPUT_SIZE, NN_ENCODER_SIZE)
        self.enc_ln = nn.LayerNorm(NN_ENCODER_SIZE, eps=1e-5)
        self.gru = nn.GRUCell(NN_ENCODER_SIZE, NN_GRU_HIDDEN_SIZE)
        self.head1 = nn.Linear(NN_GRU_HIDDEN_SIZE, NN_HEAD_HIDDEN_SIZE)
        self.head2 = nn.Linear(NN_HEAD_HIDDEN_SIZE, NN_OUTPUT_SIZE)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.enc_fc.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.enc_fc.bias)
        nn.init.ones_(self.enc_ln.weight)
        nn.init.zeros_(self.enc_ln.bias)

        nn.init.orthogonal_(self.gru.weight_ih)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)

        nn.init.orthogonal_(self.head1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.head1.bias)
        nn.init.orthogonal_(self.head2.weight, gain=0.05)
        nn.init.zeros_(self.head2.bias)

        # Clean discrete bias priors (avoid spamming reload/grenade/switch on step 0)
        with torch.no_grad():
            disc_priors = torch.tensor([-0.3, -0.4, -1.0, -1.5, -1.2, -0.8, -2.2, -2.2], dtype=torch.float32)
            self.head2.bias[4:].copy_(disc_priors)

    def set_obs_norm(self, mean: torch.Tensor, inv_std: torch.Tensor) -> None:
        with torch.no_grad():
            self.obs_mean.copy_(mean.to(self.obs_mean.device, dtype=torch.float32))
            self.obs_inv_std.copy_(inv_std.to(self.obs_inv_std.device, dtype=torch.float32))

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs - self.obs_mean) * self.obs_inv_std).clamp(-OBS_NORM_CLIP, OBS_NORM_CLIP)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.normalize_obs(obs)
        return F.silu(self.enc_ln(self.enc_fc(x)))

    def forward_logits_step(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step recurrent forward: obs [B, 64], h [B, 128] -> (logits [B, 12], next_h [B, 128])."""
        enc = self.encode(obs)
        next_h = self.gru(enc, h)
        head = F.silu(self.head1(next_h))
        logits = self.head2(head)
        return logits, next_h

    def forward_logits_sequence(
        self,
        obs_seq: torch.Tensor,
        h0: torch.Tensor,
        ep_start_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Truncated BPTT sequence forward with exact per-step episode-boundary hidden state resets!
        Args:
          obs_seq:      [T, B, 64]
          h0:           [B, 128]
          ep_start_seq: [T, B] float (1.0 on episode reset boundary BEFORE step t, else 0.0)
        Returns:
          logits_seq:   [T, B, 12]
          h_seq:        [T, B, 128]
        """
        T, B, _ = obs_seq.shape
        enc_seq = self.encode(obs_seq.reshape(T * B, NN_INPUT_SIZE)).reshape(T, B, NN_ENCODER_SIZE)

        h = h0
        hs = []
        for t in range(T):
            # Reset hidden state cleanly at episode boundaries so no gradient leaks across episodes
            reset_mask = (1.0 - ep_start_seq[t]).unsqueeze(-1)
            h = self.gru(enc_seq[t], h * reset_mask)
            hs.append(h)

        h_seq = torch.stack(hs, dim=0)  # [T, B, 128]
        head_seq = F.silu(self.head1(h_seq))
        logits_seq = self.head2(head_seq)
        return logits_seq, h_seq

    def forward(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact deterministic browser inference parity: returns (outputs [B, 12], next_h [B, 128])."""
        logits, next_h = self.forward_logits_step(obs, h)
        out_cont = torch.tanh(logits[:, :4])
        out_disc = torch.sigmoid(logits[:, 4:])
        return torch.cat([out_cont, out_disc], dim=-1), next_h

    def export_flat_buffer(self) -> torch.Tensor:
        """Packs obs norm + all 116,684 weights in exact `NeuralNet.ts` order."""
        parts = [
            self.obs_mean.detach().reshape(-1),
            self.obs_inv_std.detach().reshape(-1),
            self.enc_fc.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.enc_fc.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.enc_ln.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.enc_ln.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.weight_ih.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.bias_ih.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.weight_hh.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.gru.bias_hh.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head1.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head2.weight.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
            self.head2.bias.detach().reshape(-1).clamp(-WEIGHT_CLAMP, WEIGHT_CLAMP),
        ]
        flat = torch.cat(parts, dim=0)
        assert flat.numel() == TOTAL_BUFFER_FLOATS, f"Expected {TOTAL_BUFFER_FLOATS}, got {flat.numel()}"
        return flat

    def load_flat_buffer(self, flat: torch.Tensor) -> None:
        """Loads a flat 116,812-float buffer into this LazarusGRU in-place."""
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
            self.gru.weight_ih.copy_(take(GRU_WIH_SIZE).view(GRU_GATES, NN_ENCODER_SIZE))
            self.gru.bias_ih.copy_(take(GRU_BIH_SIZE))
            self.gru.weight_hh.copy_(take(GRU_WHH_SIZE).view(GRU_GATES, NN_GRU_HIDDEN_SIZE))
            self.gru.bias_hh.copy_(take(GRU_BHH_SIZE))
            self.head1.weight.copy_(take(HEAD1_W_SIZE).view(NN_HEAD_HIDDEN_SIZE, NN_GRU_HIDDEN_SIZE))
            self.head1.bias.copy_(take(HEAD1_B_SIZE))
            self.head2.weight.copy_(take(HEAD2_W_SIZE).view(NN_OUTPUT_SIZE, NN_HEAD_HIDDEN_SIZE))
            self.head2.bias.copy_(take(HEAD2_B_SIZE))
        assert off == TOTAL_BUFFER_FLOATS

    def export_f16_b64(self) -> str:
        return encode_f32_to_f16_b64(self.export_flat_buffer())

    def load_f16_b64(self, b64: str) -> None:
        self.load_flat_buffer(decode_f16_b64_to_f32(b64, TOTAL_BUFFER_FLOATS))


class LazarusRecurrentPPO(nn.Module):
    """
    Asymmetric Recurrent PPO Actor-Critic with PopArt Value Normalization.
      - Actor:  exact 116,684-param `LazarusGRU` observing ONLY the 64 browser sensors.
      - Critic: separate GRU(128) reading [normalized_obs(64) | privileged_state(16)] -> PopArt value head.
                The critic is completely discarded when exporting weights to TypeScript.
    """

    def __init__(self) -> None:
        super().__init__()
        self.actor = LazarusGRU()
        # Learnable continuous action log-std for [moveFwd, moveStrafe, turnYaw, aimPitch]
        self.log_std = nn.Parameter(torch.tensor([-0.55, -0.55, -0.70, -0.85], dtype=torch.float32))

        # Separate Asymmetric Recurrent Critic
        critic_in = NN_INPUT_SIZE + CRITIC_PRIVILEGED_SIZE
        self.critic_enc = nn.Linear(critic_in, 128)
        self.critic_ln = nn.LayerNorm(128, eps=1e-5)
        self.critic_gru = nn.GRUCell(128, 128)
        self.critic_head = nn.Linear(128, 64)
        self.critic_popart = PopArtValueHead(64)

        nn.init.orthogonal_(self.critic_enc.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_enc.bias)
        nn.init.orthogonal_(self.critic_gru.weight_ih)
        nn.init.orthogonal_(self.critic_gru.weight_hh)
        nn.init.zeros_(self.critic_gru.bias_ih)
        nn.init.zeros_(self.critic_gru.bias_hh)
        nn.init.orthogonal_(self.critic_head.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_head.bias)

    def _critic_step(self, norm_obs: torch.Tensor, priv: torch.Tensor, hc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_in = torch.cat([norm_obs, priv], dim=-1)
        c_enc = F.silu(self.critic_ln(self.critic_enc(c_in)))
        next_hc = self.critic_gru(c_enc, hc)
        c_feat = F.silu(self.critic_head(next_hc))
        val_denorm = self.critic_popart.forward_denormalized(c_feat)
        return val_denorm, next_hc

    @torch.no_grad()
    def act_step(
        self,
        obs: torch.Tensor,
        priv: torch.Tensor,
        ha: torch.Tensor,
        hc: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Collects one rollout step across B parallel environments.
        Returns:
          env_out  [B, 12]  action in exact NeuralNet output range ([0..3] in [-1,1], [4..11] in {0.01,0.99} or sigmoid)
          raw_act  [B, 12]  sampled continuous + binary discrete action for PPO log-prob replay
          log_prob [B]
          val      [B]      denormalized scalar value V(s)
          next_ha  [B, 128]
          next_hc  [B, 128]
        """
        norm_obs = self.actor.normalize_obs(obs)
        enc = F.silu(self.actor.enc_ln(self.actor.enc_fc(norm_obs)))
        next_ha = self.actor.gru(enc, ha)
        logits = self.actor.head2(F.silu(self.actor.head1(next_ha)))

        cont_mean = torch.tanh(logits[:, :4])
        cont_std = torch.exp(self.log_std.clamp(-2.5, 0.15)).unsqueeze(0).expand_as(cont_mean)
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
        val, next_hc = self._critic_step(norm_obs, priv, hc)
        return env_out, raw_act, log_prob, val, next_ha, next_hc

    @torch.no_grad()
    def get_value_step(self, obs: torch.Tensor, priv: torch.Tensor, hc: torch.Tensor) -> torch.Tensor:
        norm_obs = self.actor.normalize_obs(obs)
        val, _ = self._critic_step(norm_obs, priv, hc)
        return val

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        priv_seq: torch.Tensor,
        act_seq: torch.Tensor,
        ha0: torch.Tensor,
        hc0: torch.Tensor,
        ep_start_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates a batch of truncated BPTT chunks [T, M, ...] with exact hidden-state reset masks.
        Returns:
          log_prob     [T, M]
          entropy      [T, M]
          val_norm     [T, M]  (normalized value for PopArt MSE loss)
          val_denorm   [T, M]  (denormalized value for value clipping / diagnostics)
        """
        T, M, _ = obs_seq.shape
        norm_obs_flat = self.actor.normalize_obs(obs_seq.reshape(T * M, NN_INPUT_SIZE))
        norm_obs_seq = norm_obs_flat.reshape(T, M, NN_INPUT_SIZE)

        # Actor sequence unroll with hidden reset masks
        a_enc_seq = F.silu(self.actor.enc_ln(self.actor.enc_fc(norm_obs_flat))).reshape(T, M, NN_ENCODER_SIZE)
        # Critic sequence unroll with hidden reset masks
        c_in_flat = torch.cat([norm_obs_flat, priv_seq.reshape(T * M, CRITIC_PRIVILEGED_SIZE)], dim=-1)
        c_enc_seq = F.silu(self.critic_ln(self.critic_enc(c_in_flat))).reshape(T, M, 128)

        ha = ha0
        hc = hc0
        has, hcs = [], []
        for t in range(T):
            keep = (1.0 - ep_start_seq[t]).unsqueeze(-1)
            ha = self.actor.gru(a_enc_seq[t], ha * keep)
            hc = self.critic_gru(c_enc_seq[t], hc * keep)
            has.append(ha)
            hcs.append(hc)

        ha_seq = torch.stack(has, dim=0)  # [T, M, 128]
        hc_seq = torch.stack(hcs, dim=0)  # [T, M, 128]

        logits = self.actor.head2(F.silu(self.actor.head1(ha_seq)))  # [T, M, 12]
        cont_mean = torch.tanh(logits[:, :, :4])
        cont_std = torch.exp(self.log_std.clamp(-2.5, 0.15)).view(1, 1, 4).expand_as(cont_mean)
        disc_logits = logits[:, :, 4:]

        cont_dist = torch.distributions.Normal(cont_mean, cont_std)
        disc_dist = torch.distributions.Bernoulli(logits=disc_logits)

        a_cont = act_seq[:, :, :4]
        a_disc = act_seq[:, :, 4:]

        log_prob = cont_dist.log_prob(a_cont).sum(dim=-1) + disc_dist.log_prob(a_disc).sum(dim=-1)
        entropy = cont_dist.entropy().sum(dim=-1) + disc_dist.entropy().sum(dim=-1)

        c_feat = F.silu(self.critic_head(hc_seq))
        val_norm = self.critic_popart.forward_normalized(c_feat)
        val_denorm = val_norm * self.critic_popart.sigma + self.critic_popart.mu
        return log_prob, entropy, val_norm, val_denorm


# ============================================================================
# 1:1 Serialization with src/ai/trainedBrains.ts
# ============================================================================

def load_trained_brains_ts(ts_path: str | Path) -> dict[str, Any]:
    """Parses `export const TRAINED_BRAINS: TrainedBrainBundle = { ... };` directly."""
    text = Path(ts_path).read_text(encoding="utf-8")
    match = re.search(
        r"export\s+const\s+TRAINED_BRAINS\s*:\s*TrainedBrainBundle\s*=\s*(\{[\s\S]*\})\s*;\s*$",
        text,
    )
    if not match:
        raise ValueError(f"Could not locate TRAINED_BRAINS JSON object inside {ts_path}")
    return json.loads(match.group(1))


def write_trained_brains_ts(ts_path: str | Path, bundle: dict[str, Any]) -> None:
    """Writes a valid, compact, strictly-typed `src/ai/trainedBrains.ts` file."""
    header = (
        "// Auto-generated by Project Lazarus v2 GPU Recurrent PPO Trainer (gpu_trainer/train_gpu.py)\n"
        "// 116,684-parameter GRU policy checkpoints stored as compact IEEE-754 Float16 base64.\n"
        "import type { TrainedBrainBundle } from './types';\n\n"
        "export const TRAINED_BRAINS: TrainedBrainBundle = "
    )
    body = json.dumps(bundle, indent=2)
    Path(ts_path).write_text(header + body + ";\n", encoding="utf-8")
