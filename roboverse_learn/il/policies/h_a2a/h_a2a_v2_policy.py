"""
H-A2A v2: the Tier 1 event head memorised the 34 demonstrated trajectories (p(switch) = 1.00 on its training windows,
0.27 on a held-out demonstration, ~0 for the release; see README "Why H-A2A fails"). v2 keeps everything of H-A2A
and adds three optional, independent changes against memorisation, to be chosen on validation states
(scripts/h_a2a/v2_select.sh), never on the test states:

  head_stop_grad       the event loss does not train the image encoder / history encoder: the head reads their
                       features (detached), so it cannot shape them to recognise individual demonstrations
  head_dropout         dropout between the two layers of the head
  label_smooth_sigma   soft event targets over the switch step: for k* >= 1 a Gaussian over k = 1..8 with this
                       standard deviation (in control steps), since the demonstrated switch time is itself uncertain
                       by a step or two; k* = 0 (no switch) stays one-hot

The arm (A2A flow), the decision rule, b_{t-1} handling and inference are those of HA2AImagePolicy.
Oversampling is set as before with oversample_rho (the v2 configs use 1: no oversampling, threshold 0.5).
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .h_a2a_policy import HA2AImagePolicy
from .labels import binarize, event_labels


def smooth_event_targets(k_star: torch.Tensor, n_classes: int, sigma: float) -> torch.Tensor:
    """(B,) integer labels in 0..n_classes-1 -> (B, n_classes) soft targets. 0 stays one-hot."""
    B = k_star.shape[0]
    target = torch.zeros(B, n_classes, device=k_star.device, dtype=torch.float32)
    sw = k_star > 0
    target[~sw, 0] = 1.0
    if sw.any():
        if sigma <= 0:
            target[sw, k_star[sw]] = 1.0
        else:
            ks = torch.arange(1, n_classes, device=k_star.device, dtype=torch.float32)  # 1..H
            w = torch.exp(-0.5 * ((ks[None, :] - k_star[sw, None].float()) / sigma) ** 2)
            target[sw, 1:] = w / w.sum(dim=1, keepdim=True)
    return target


class HA2AV2ImagePolicy(HA2AImagePolicy):
    def __init__(self, *args, head_stop_grad: bool = False, head_dropout: float = 0.0,
                 label_smooth_sigma: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.head_stop_grad = bool(head_stop_grad)
        self.head_dropout = float(head_dropout)
        self.label_smooth_sigma = float(label_smooth_sigma)
        if self.head_dropout > 0:
            lin1, act, lin2 = self.gripper_net[0], self.gripper_net[1], self.gripper_net[2]
            self.gripper_net = nn.Sequential(lin1, act, nn.Dropout(self.head_dropout), lin2)
        self._b_dim = self.b_embed.embedding_dim

    def _encode(self, nobs, b_prev):
        z0, cond, head_in = super()._encode(nobs, b_prev)
        if self.head_stop_grad:
            # obs features and z0 are detached for the head; the b_{t-1} embedding still learns through it
            head_in = torch.cat([head_in[..., : -self._b_dim].detach(), head_in[..., -self._b_dim:]], dim=-1)
        return z0, cond, head_in

    def compute_loss(self, batch):
        # identical to HA2AImagePolicy.compute_loss except the event loss (soft targets when label_smooth_sigma > 0)
        assert "valid_mask" not in batch
        raw_actions = batch["action"]
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(raw_actions)

        k_star, b_prev = event_labels(
            raw_actions, n_obs_steps=self.n_obs_steps, chunk=self.n_action_steps, finger_idx=self.finger_idx,
            executed_prev=batch.get("gripper_cmd_prev"),
        )
        z0, cond, head_in = self._encode(nobs, b_prev)

        fs, fe = self.future_start, self.future_start + self.n_action_steps
        future_arm = nactions[:, fs:fe][..., self.arm_dims]
        z1 = self.action_encoder(future_arm)

        flow_loss, _ = self.flow_matcher.compute_loss(self.flow_net, target=z1, start=z0, global_cond=cond)
        loss = flow_loss
        m: Dict[str, float] = {"flow_loss": flow_loss.item()}
        if self.decode_flow_latents:
            z1_hat = self._sample_arm_latent(z0, cond)
            if self.consistency_weight > 0:
                cons = F.mse_loss(z1_hat, z1)
                loss = loss + self.consistency_weight * cons
                m["consistency_loss"] = cons.item()
            if self.action_ae["flow_recon_weight"] > 0:
                rec = F.l1_loss(self.action_decoder(z1_hat), future_arm)
                loss = loss + self.action_ae["flow_recon_weight"] * rec
                m["flow_action_recon_loss"] = rec.item()
        if self.action_ae["enc_recon_weight"] > 0:
            rec = F.l1_loss(self.action_decoder(z1), future_arm)
            loss = loss + self.action_ae["enc_recon_weight"] * rec
            m["enc_action_recon_loss"] = rec.item()

        logits = self.gripper_net(head_in)
        if self.gripper_head == "event":
            if self.label_smooth_sigma > 0:
                target = smooth_event_targets(k_star, logits.shape[-1], self.label_smooth_sigma)
                g_loss = -(target * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
            else:
                g_loss = F.cross_entropy(logits.float(), k_star)
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                m["event_acc"] = (pred == k_star).float().mean().item()
                sw = k_star > 0
                if sw.any():
                    m["event_acc_switch"] = (pred[sw] == k_star[sw]).float().mean().item()
        else:
            target = binarize(raw_actions[:, fs:fe, self.finger_idx]).float()
            g_loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        loss = loss + self.lambda_g * g_loss
        m["gripper_loss"] = g_loss.item()
        m["switch_frac"] = (k_star > 0).float().mean().item()
        self.last_metrics = m
        return loss
