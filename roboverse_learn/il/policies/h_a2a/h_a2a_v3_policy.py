"""
H-A2A v3: two changes aimed at how the event head fails in closed loop (76% of H-A2A's failures are "never closed" or
"never released").

The head predicts a CHANGE relative to b_{t-1}. In the demonstrations every switch happens on time, so no training window
shows "the switch should already have happened": when the head misses a switch at test time, the next window has no
counterpart in the data and the head keeps answering "no switch".

  prev_flip_prob    late-switch augmentation. With this probability a training window gets the opposite b_{t-1} (and finger
                    history that agrees with it), and its label is recomputed with the same rule,
                    k* = min{i : b_{t+i-1} != b_{t-1}}. After a missed close this gives k* = 1: close now.
  arm_conditioned   the head also reads the arm latent the flow has just generated, so the switch is timed on the arm motion
                    that will be executed instead of being predicted independently of it.

Everything else (flow, losses, decision rule, v2 options) is inherited.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .h_a2a_v2_policy import HA2AV2ImagePolicy, smooth_event_targets
from .labels import binarize, decode_events, event_decision, finger_targets


def switch_labels(b_future: torch.Tensor, b_prev: torch.Tensor) -> torch.Tensor:
    """k* of event_labels for a given b_{t-1}: b_future (B, H) in {0, 1}, b_prev (B,) -> (B,) in {0..H}."""
    diff = b_future != b_prev[:, None]
    first = diff.long().argmax(dim=1) + 1
    return torch.where(diff.any(dim=1), first, torch.zeros_like(first))


class HA2AV3ImagePolicy(HA2AV2ImagePolicy):
    def __init__(
        self,
        *args,
        prev_flip_prob: float = 0.0,
        arm_conditioned: bool = False,
        open_measured: float = 0.04,
        closed_measured: float = 0.005,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert self.gripper_head == "event", "v3 changes the event head only"
        assert 0.0 <= prev_flip_prob < 1.0, prev_flip_prob
        self.prev_flip_prob = float(prev_flip_prob)
        self.arm_conditioned = bool(arm_conditioned)
        self.finger_state = (float(open_measured), float(closed_measured))
        if self.arm_conditioned:
            lin = self.gripper_net[0]
            self.gripper_net[0] = nn.Linear(lin.in_features + self.latent_dim, lin.out_features)

    # ------------------------------------------------------------------ pieces

    def _flip_previous(self, agent_pos, b_prev) -> Tuple[torch.Tensor, torch.Tensor]:
        """Give a random subset of the windows the opposite last command and a finger history that agrees with it."""
        flip = torch.rand(b_prev.shape[0], device=b_prev.device) < self.prev_flip_prob
        b_new = torch.where(flip, 1 - b_prev, b_prev)
        agent_pos = agent_pos.clone()
        open_v, closed_v = self.finger_state
        value = torch.where(b_new.bool(), closed_v, open_v).to(agent_pos.dtype)
        for d in self.finger_dims:
            agent_pos[flip, : self.n_obs_steps, d] = value[flip, None]
        return agent_pos, b_new

    def _head(self, head_in, z1_hat):
        if self.arm_conditioned:
            head_in = torch.cat([z1_hat.detach(), head_in], dim=-1)
        return self.gripper_net(head_in)

    # ------------------------------------------------------------------ training

    def compute_loss(self, batch):
        assert "valid_mask" not in batch
        raw_actions = batch["action"]  # unnormalized
        fs, fe = self.future_start, self.future_start + self.n_action_steps
        b = binarize(raw_actions[:, :fe, self.finger_idx])
        b_prev, b_future = b[:, fs - 1], b[:, fs:fe]

        obs = dict(batch["obs"])
        if self.training and self.prev_flip_prob > 0:
            obs["agent_pos"], b_prev = self._flip_previous(obs["agent_pos"], b_prev)
        k_star = switch_labels(b_future, b_prev)

        nobs = self.normalizer.normalize(obs)
        nactions = self.normalizer["action"].normalize(raw_actions)
        z0, cond, head_in = self._encode(nobs, b_prev)

        # ---- arm: A2A losses, unchanged
        future_arm = nactions[:, fs:fe][..., self.arm_dims]
        z1 = self.action_encoder(future_arm)
        flow_loss, _ = self.flow_matcher.compute_loss(self.flow_net, target=z1, start=z0, global_cond=cond)
        loss = flow_loss
        m: Dict[str, float] = {"flow_loss": flow_loss.item()}
        z1_hat = self._sample_arm_latent(z0, cond) if (self.decode_flow_latents or self.arm_conditioned) else None
        if self.decode_flow_latents:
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

        # ---- gripper events
        logits = self._head(head_in, z1_hat).float()
        if self.label_smooth_sigma > 0:
            target = smooth_event_targets(k_star, logits.shape[-1], self.label_smooth_sigma)
            g_loss = -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        else:
            g_loss = F.cross_entropy(logits, k_star)
        loss = loss + self.lambda_g * g_loss
        with torch.no_grad():
            pred, sw = logits.argmax(dim=-1), k_star > 0
            m["event_acc"] = (pred == k_star).float().mean().item()
            if sw.any():
                m["event_acc_switch"] = (pred[sw] == k_star[sw]).float().mean().item()
        m["gripper_loss"] = g_loss.item()
        m["switch_frac"] = (k_star > 0).float().mean().item()
        self.last_metrics = m
        return loss

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs_dict = dict(obs_dict)
        b_given = obs_dict.pop("gripper_cmd_prev", None)
        nobs = self.normalizer.normalize(obs_dict)
        ref = next(iter(nobs.values()))
        B, device = ref.shape[0], ref.device
        b_prev = self._get_b_prev({} if b_given is None else {"gripper_cmd_prev": b_given}, B, device)

        z0, cond, head_in = self._encode(nobs, b_prev)
        z1_hat = self._sample_arm_latent(z0, cond)
        full = torch.zeros(B, self.n_action_steps, self.action_dim, device=device, dtype=torch.float32)
        full[..., self.arm_dims] = self.action_decoder(z1_hat).float()
        full = self.normalizer["action"].unnormalize(full).float()

        k_hat = event_decision(self._head(head_in, z1_hat).float(), rho=self.decision_rho)
        b_chunk = decode_events(k_hat, b_prev, chunk=self.n_action_steps)
        full[..., self.finger_dims] = finger_targets(b_chunk, self.n_fingers).to(device)
        if b_given is None:
            self._b_prev = b_chunk[:, -1].clone()
        return {"action": full, "action_pred": full, "gripper_cmd": b_chunk, "k_hat": k_hat}
