"""
H-A2A v4: one flow, two output types.

H-A2A (v1-v3) takes the gripper out of the flow and lets a separate head answer "when is the next switch?". That head sees few
switches, is not tied to the arm motion that is executed, and asks for a change, so a missed switch is not corrected.
v4 keeps the hybrid idea but moves the split from the flow to the decoder:

    flow      A2A as released: latent of the last 8 measured joint positions (fingers included) -> latent of the next 8 actions
    decoder   one network with two kinds of output per step: 7 arm joints (regression, L1 as in A2A) and one open / closed
              logit (classification, binary cross-entropy)

Arm and gripper therefore come from the same generated latent, the gripper is open or closed at every step by construction,
and the question is the STATE of the gripper at each step, not its next change: a switch that was missed in one chunk can still
be made in the next. No last command b_{t-1}, no oversampling, no decision threshold to choose.

    history_source     "full" (default): 9-d flow source as in A2A | "arm": fingers left out of the source
    history_noise_std  Gaussian noise on the normalized flow source during training and inference (A2A-Noise in the A2A paper)
"""

from typing import Dict

import torch
import torch.nn.functional as F

from roboverse_learn.il.policies.a2a.a2a_policy import A2AImagePolicy
from roboverse_learn.il.policies.a2a.action_ae import CNNActionEncoder, SimpleActionDecoder
from roboverse_learn.il.utils.pytorch_util import dict_apply

from .labels import binarize, finger_targets


class HA2AV4ImagePolicy(A2AImagePolicy):
    def __init__(self, *args, finger_dims=(0, 1), lambda_g: float = 1.0, history_source: str = "full", history_noise_std: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        assert history_source in ("full", "arm"), history_source
        self.finger_dims = [int(i) for i in finger_dims]
        self.arm_dims = [i for i in range(self.action_dim) if i not in self.finger_dims]
        self.finger_idx, self.n_fingers = self.finger_dims[0], len(self.finger_dims)
        self.lambda_g = float(lambda_g)
        self.history_source = history_source
        self.history_noise_std = float(history_noise_std)
        net = self.action_ae.net
        self.action_decoder = SimpleActionDecoder(
            dec_hidden_dim=net.dec_hidden_dim,
            latent_dim=self.latent_dim,
            pred_horizon=self.future_horizon,
            action_dim=len(self.arm_dims) + 1,
            num_layers=net.num_layers,
            dropout=net.dropout,
        )
        if history_source == "arm":
            self.history_action_encoder = CNNActionEncoder(
                pred_horizon=self.n_obs_steps, action_dim=len(self.arm_dims), latent_dim=self.latent_dim, hidden_dim=net.enc_hidden_dim
            )
        self.last_metrics: Dict[str, float] = {}

    # ------------------------------------------------------------------ shared pieces

    def _encode(self, nobs):
        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        B = nobs["agent_pos"].shape[0]
        cond = self.obs_projector(self.obs_encoder(this_nobs).reshape(B, -1))
        history = nobs["agent_pos"][:, : self.n_obs_steps, :]
        if self.history_source == "arm":
            history = history[..., self.arm_dims]
        if self.history_noise_std > 0:
            history = history + torch.randn_like(history) * self.history_noise_std
        return self.history_action_encoder(history), cond

    def _generate(self, z0, cond):
        return self.flow_matcher.sample(
            self.flow_net, shape=z0.shape, device=z0.device, start=z0, num_steps=self.num_sampling_steps, global_cond=cond
        )

    def _decode(self, z):
        """Latent -> (arm (B, 8, 7) normalized, gripper logits (B, 8); positive = closed)."""
        out = self.action_decoder(z)
        return out[..., :-1], out[..., -1]

    def _reconstruction(self, z, arm, b):
        arm_hat, logits = self._decode(z)
        return F.l1_loss(arm_hat, arm), F.binary_cross_entropy_with_logits(logits.float(), b.float()), logits

    # ------------------------------------------------------------------ training

    def compute_loss(self, batch):
        assert "valid_mask" not in batch
        fs, fe = self.n_obs_steps - 1, self.n_obs_steps - 1 + self.n_action_steps
        nobs = self.normalizer.normalize(batch["obs"])
        future = self.normalizer["action"].normalize(batch["action"])[:, fs:fe].clone()
        b = binarize(batch["action"][:, fs:fe, self.finger_idx])  # unnormalized: the 0.02 threshold is in joint units
        future[..., self.finger_dims] = (1.0 - 2.0 * b.to(future.dtype))[..., None]  # open = +1, closed = -1

        z0, cond = self._encode(nobs)
        z1 = self.action_encoder(future)
        flow_loss, _ = self.flow_matcher.compute_loss(self.flow_net, target=z1, start=z0, global_cond=cond)
        loss = flow_loss
        m = {"flow_loss": flow_loss.item()}
        arm = future[..., self.arm_dims]
        if self.decode_flow_latents:
            z1_hat = self._generate(z0, cond)
            if self.consistency_weight > 0:
                cons = F.mse_loss(z1_hat, z1)
                loss = loss + self.consistency_weight * cons
                m["consistency_loss"] = cons.item()
            if self.action_ae["flow_recon_weight"] > 0:
                rec, bce, logits = self._reconstruction(z1_hat, arm, b)
                loss = loss + self.action_ae["flow_recon_weight"] * (rec + self.lambda_g * bce)
                m["flow_action_recon_loss"], m["gripper_loss"] = rec.item(), bce.item()
                m["gripper_acc"] = ((logits > 0).long() == b).float().mean().item()
        if self.action_ae["enc_recon_weight"] > 0:
            rec, bce, _ = self._reconstruction(z1, arm, b)
            loss = loss + self.action_ae["enc_recon_weight"] * (rec + self.lambda_g * bce)
            m["enc_action_recon_loss"], m["enc_gripper_loss"] = rec.item(), bce.item()
        self.last_metrics = m
        return loss

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        z0, cond = self._encode(nobs)
        arm, logits = self._decode(self._generate(z0, cond))
        full = torch.zeros(*arm.shape[:2], self.action_dim, device=arm.device, dtype=torch.float32)
        full[..., self.arm_dims] = arm.float()
        full = self.normalizer["action"].unnormalize(full).float()
        b = (logits > 0).long()
        full[..., self.finger_dims] = finger_targets(b, self.n_fingers).to(full.device)
        return {"action": full, "action_pred": full, "gripper_cmd": b, "gripper_prob": torch.sigmoid(logits.float())}
