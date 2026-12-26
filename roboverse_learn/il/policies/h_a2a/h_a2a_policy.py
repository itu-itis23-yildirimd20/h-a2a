"""
H-A2A: hybrid Action-to-Action flow matching (proposal Sec. IV).

    arm     : A2A's history-to-future latent flow, restricted to the 7 arm joints
              (finger_dims gives the finger entries; RoboVerse puts them first),
              with the flow condition extended to [c, b_{t-1}]
    gripper : left out of the flow; a categorical event head predicts the chunk step
              of the next switch (gripper_head="event"), or, for the A2A-BCE baseline,
              a per-step binary head trained with BCE (gripper_head="bce")

Config knobs used by the experiments:
    gripper_head    "event" (H-A2A) | "bce" (A2A-BCE)
    history_source  "arm" (7-d source, default) | "full" (9-d source, RQ3 ablation)
    oversample_rho  rho of the train-loader oversampling; also sets the event decision
                    threshold rho / (1 + rho). null = no oversampling, threshold 0.5
    lambda_g        weight of the gripper loss

The arm losses are A2A's as released (flow MSE, latent consistency MSE, flow and
encoder reconstruction L1), unchanged in form and weight.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from roboverse_learn.il.policies.a2a.action_ae import CNNActionEncoder, SimpleActionDecoder
from roboverse_learn.il.policies.base_image_policy import BaseImagePolicy
from roboverse_learn.il.utils.flow.flow_matchers import TorchFlowMatcher
from roboverse_learn.il.utils.models.flow_net import SimpleFlowNet
from roboverse_learn.il.utils.normalizer import LinearNormalizer
from roboverse_learn.il.utils.pytorch_util import dict_apply

from .labels import binarize, decode_events, event_decision, event_labels, finger_targets


class HA2AImagePolicy(BaseImagePolicy):
    def __init__(
        self,
        shape_meta: dict,
        obs_encoder: nn.Module,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        flow_net,
        flow_matcher: TorchFlowMatcher,
        decode_flow_latents: bool = True,
        consistency_weight: float = 1.0,
        latent_dim: int = 512,
        action_ae=None,
        # H-A2A
        finger_dims=(0, 1),  # RoboVerse joint_pos order: fingers first, arm at 2..8
        gripper_head: str = "event",
        history_source: str = "arm",
        lambda_g: float = 1.0,
        oversample_rho: Optional[float] = 4.0,
        b_embed_dim: int = 32,
        head_hidden_dim: int = 512,
        bce_threshold: float = 0.5,
        **kwargs,
    ):
        super().__init__()

        action_dim = shape_meta["action"]["shape"][0]
        finger_dims = [int(i) for i in finger_dims]
        arm_dims = [i for i in range(action_dim) if i not in finger_dims]
        assert len(finger_dims) >= 1 and all(0 <= i < action_dim for i in finger_dims), finger_dims
        assert gripper_head in ("event", "bce"), gripper_head
        assert history_source in ("arm", "full"), history_source
        assert n_obs_steps >= 2, "b_{t-1} needs the action before the chunk"

        self.action_dim = action_dim
        self.finger_dims = finger_dims
        self.arm_dims = arm_dims
        self.arm_dim = len(arm_dims)
        self.finger_idx = finger_dims[0]  # the finger target that defines b_t
        self.n_fingers = len(finger_dims)
        self.gripper_head = gripper_head
        self.history_source = history_source
        self.lambda_g = lambda_g
        self.oversample_rho = oversample_rho
        self.decision_rho = 1.0 if oversample_rho is None else float(oversample_rho)
        self.bce_threshold = bce_threshold

        self.horizon = horizon
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.future_start = n_obs_steps - 1
        self.latent_dim = latent_dim
        self.decode_flow_latents = decode_flow_latents
        self.consistency_weight = consistency_weight
        self.flow_matcher = flow_matcher
        self.num_sampling_steps = flow_matcher.num_sampling_steps
        self.action_ae = action_ae
        self.kwargs = kwargs

        # condition c: image features + measured joints (obs_encoder handles both), as in A2A
        self.obs_encoder = obs_encoder
        obs_feature_dim = obs_encoder.output_shape()[0]
        self.obs_projector = nn.Linear(obs_feature_dim * n_obs_steps, latent_dim)

        # b_{t-1} enters the flow condition and the event head
        self.b_embed = nn.Embedding(2, b_embed_dim)

        self.flow_net = SimpleFlowNet(
            input_dim=latent_dim,
            hidden_dim=flow_net.hidden_dim,
            output_dim=latent_dim,
            num_layers=flow_net.num_layers,
            mlp_ratio=flow_net.mlp_ratio,
            dropout=flow_net.dropout,
            condition_dim=latent_dim + b_embed_dim,
        )

        history_dim = self.arm_dim if history_source == "arm" else action_dim
        self.history_action_encoder = CNNActionEncoder(
            pred_horizon=n_obs_steps,
            action_dim=history_dim,
            latent_dim=latent_dim,
            hidden_dim=action_ae.net.enc_hidden_dim,
        )
        self.action_encoder = CNNActionEncoder(
            pred_horizon=n_action_steps,
            action_dim=self.arm_dim,
            latent_dim=latent_dim,
            hidden_dim=action_ae.net.enc_hidden_dim,
        )
        self.action_decoder = SimpleActionDecoder(
            dec_hidden_dim=action_ae.net.dec_hidden_dim,
            latent_dim=latent_dim,
            pred_horizon=n_action_steps,
            action_dim=self.arm_dim,
            num_layers=action_ae.net.num_layers,
            dropout=action_ae.net.dropout,
        )

        # gripper head g(c, z0, b_{t-1}): two-layer MLP
        head_out = n_action_steps + 1 if gripper_head == "event" else n_action_steps
        self.gripper_net = nn.Sequential(
            nn.Linear(latent_dim + latent_dim + b_embed_dim, head_hidden_dim),
            nn.Mish(),
            nn.Linear(head_hidden_dim, head_out),
        )

        self.normalizer = LinearNormalizer()
        self.last_metrics: Dict[str, float] = {}
        self._b_prev: Optional[torch.Tensor] = None  # last executed command, per env

    # ------------------------------------------------------------------ shared pieces

    def _encode(self, nobs: Dict[str, torch.Tensor], b_prev: torch.Tensor):
        B = b_prev.shape[0]
        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        obs_latents = self.obs_projector(self.obs_encoder(this_nobs).reshape(B, -1))

        history = nobs["agent_pos"][:, : self.n_obs_steps, :]
        if self.history_source == "arm":
            history = history[..., self.arm_dims]
        z0 = self.history_action_encoder(history)

        b_emb = self.b_embed(b_prev.long())
        cond = torch.cat([obs_latents, b_emb], dim=-1)
        head_in = torch.cat([obs_latents, z0, b_emb], dim=-1)
        return z0, cond, head_in

    def _sample_arm_latent(self, z0, cond):
        return self.flow_matcher.sample(
            self.flow_net,
            shape=z0.shape,
            device=z0.device,
            start=z0,
            num_steps=self.num_sampling_steps,
            global_cond=cond,
        )

    # ------------------------------------------------------------------ training

    def compute_loss(self, batch):
        assert "valid_mask" not in batch
        raw_actions = batch["action"]  # unnormalized: the 0.02 threshold is in joint units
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

        # ---- arm: A2A losses
        flow_loss, _ = self.flow_matcher.compute_loss(self.flow_net, target=z1, start=z0, global_cond=cond)
        loss = flow_loss
        m = {"flow_loss": flow_loss.item()}

        if self.decode_flow_latents:
            z1_hat = self._sample_arm_latent(z0, cond)
            if self.consistency_weight > 0:
                cons = F.mse_loss(z1_hat, z1)  # MSE as in the released code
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

        # ---- gripper
        logits = self.gripper_net(head_in)
        if self.gripper_head == "event":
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
            with torch.no_grad():
                m["bce_acc"] = ((logits > 0).float() == target).float().mean().item()
        loss = loss + self.lambda_g * g_loss
        m["gripper_loss"] = g_loss.item()
        m["switch_frac"] = (k_star > 0).float().mean().item()

        self.last_metrics = m
        return loss

    # ------------------------------------------------------------------ inference

    def reset(self):
        """Call at the start of every episode: the gripper starts open."""
        self._b_prev = None

    def _get_b_prev(self, obs_dict, B, device):
        # Open-loop evaluation can pass the demo's last command explicitly.
        if "gripper_cmd_prev" in obs_dict:
            return obs_dict["gripper_cmd_prev"].to(device).long().reshape(B)
        if self._b_prev is None or self._b_prev.shape[0] != B:
            return torch.zeros(B, dtype=torch.long, device=device)
        return self._b_prev.to(device)

    @torch.no_grad()
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs_dict = dict(obs_dict)
        b_given = obs_dict.pop("gripper_cmd_prev", None)
        nobs = self.normalizer.normalize(obs_dict)
        B = next(iter(nobs.values())).shape[0]
        device = next(iter(nobs.values())).device
        b_prev = self._get_b_prev({} if b_given is None else {"gripper_cmd_prev": b_given}, B, device)

        z0, cond, head_in = self._encode(nobs, b_prev)

        # arm: flow + decode, unnormalized through the full 9-d normalizer
        arm = self.action_decoder(self._sample_arm_latent(z0, cond)).float()
        full = torch.zeros(B, self.n_action_steps, self.action_dim, device=device, dtype=torch.float32)
        full[..., self.arm_dims] = arm
        full = self.normalizer["action"].unnormalize(full).float()

        # gripper: binary chunk from the head
        logits = self.gripper_net(head_in).float()
        if self.gripper_head == "event":
            k_hat = event_decision(logits, rho=self.decision_rho)
            b_chunk = decode_events(k_hat, b_prev, chunk=self.n_action_steps)
        else:
            k_hat = None
            b_chunk = (torch.sigmoid(logits) > self.bce_threshold).long()
        full[..., self.finger_dims] = finger_targets(b_chunk, self.n_fingers).to(device)

        # all 8 actions of a chunk are executed before the next call (released protocol)
        if b_given is None:
            self._b_prev = b_chunk[:, -1].clone()

        result = {"action": full[:, : self.n_action_steps], "action_pred": full, "gripper_cmd": b_chunk}
        if k_hat is not None:
            result["k_hat"] = k_hat
        return result

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    # ------------------------------------------------------------------ runner's latent plots

    @torch.no_grad()
    def get_latents_for_visualization(self, batch):
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        history = nobs["agent_pos"][:, : self.n_obs_steps, :]
        if self.history_source == "arm":
            history = history[..., self.arm_dims]
        fs, fe = self.future_start, self.future_start + self.n_action_steps
        return self.history_action_encoder(history), self.action_encoder(nactions[:, fs:fe][..., self.arm_dims])
