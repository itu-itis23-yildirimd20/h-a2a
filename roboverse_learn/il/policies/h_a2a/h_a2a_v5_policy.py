"""
H-A2A v5: A2A proposes the motion, a separate small network reads the proposal and decides when the gripper opens and closes.

What went wrong before: in v1-v3 the gripper head decides on its own when the next switch comes, without seeing the arm motion that
will be executed. Its loss also trains the network that moves the arm, and the arm becomes less accurate (v4 shows this most
clearly: better gripper decisions, worse arm). v5 keeps what worked:

    arm      A2A as released, fingers included, trained with exactly the A2A losses
    gripper  a small recurrent network walks along the 8 predicted steps of A2A. At every step it sees the predicted joints, their
             motion and the scene, its memory starts from the measured fingers, and it answers: open or closed at this step? It is
             trained with binary cross-entropy on the path that A2A really predicts. No gradient flows back into A2A.
    labels   the commands that the motion of the recorded fingers shows (gripper_commands.py). Where a file stores commands, these are
             the labels. Where it stores finger positions, as RoboVerse's LIBERO files do, the labels are still commands, whatever the
             width of the object. gripper_labels = "threshold" takes the 0.02 m rule of A2A-Th instead.

One checkpoint therefore holds several policies with the same arm, and differences between them come from the gripper alone.
gripper_output chooses one:

    "full"   H-A2A: the gripper network sees the scene and the whole proposal, arm and fingers
    "scene"  ablation: scene and arm path, without A2A's fingers
    "path"   ablation: arm path only
    "flow"   A2A; A2A-Th when the evaluation thresholds its fingers

    history_noise_std  Gaussian noise on the normalized flow source during training and inference (0.1 = A2A-Noise in the A2A paper)
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from roboverse_learn.il.policies.a2a.a2a_policy import A2AImagePolicy
from roboverse_learn.il.utils.pytorch_util import dict_apply

from .labels import binarize, finger_targets


class GripperHead(nn.Module):
    """
    Predicted targets (B, H, path_dim), the same joints now (B, path_dim), finger history (B, n, fingers), scene features
    (B, scene_dim) -> logits (B, H), positive = closed. scene_dim = 0: the network does not see the scene.
    """

    def __init__(self, path_dim: int, scene_dim: int, n_fingers: int, n_history: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        width = hidden if scene_dim else 0
        self.scene = nn.Sequential(nn.Linear(scene_dim, hidden), nn.GELU(), nn.Dropout(dropout)) if scene_dim else None
        self.start = nn.Sequential(nn.Linear(n_history * n_fingers + width, hidden), nn.Tanh())
        self.walk = nn.GRU(2 * path_dim + width, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, path, now, fingers, cond):
        scene = self.scene(cond) if self.scene else cond[:, :0]
        motion = torch.diff(path, dim=1, prepend=now[:, None])
        steps = torch.cat([path, motion, scene[:, None].expand(-1, path.shape[1], -1)], dim=-1)
        memory = self.start(torch.cat([fingers.flatten(1), scene], dim=-1))
        return self.out(self.walk(steps, memory[None].contiguous())[0])[..., 0]


class HA2AV5ImagePolicy(A2AImagePolicy):
    def __init__(self, *args, finger_dims=(0, 1), history_noise_std: float = 0.0, head_hidden: int = 128, head_dropout: float = 0.1, gripper_labels: str = "motion", **kwargs):
        super().__init__(*args, **kwargs)
        self.finger_dims = [int(i) for i in finger_dims]
        self.arm_dims = [i for i in range(self.action_dim) if i not in self.finger_dims]
        self.finger_idx, self.n_fingers = self.finger_dims[0], len(self.finger_dims)
        self.history_noise_std = float(history_noise_std)
        assert gripper_labels in ("motion", "threshold"), gripper_labels
        self.gripper_labels = gripper_labels
        # the predicted joints that each gripper network sees
        self.head_dims = {"full": list(range(self.action_dim)), "scene": self.arm_dims, "path": self.arm_dims}
        self.heads = nn.ModuleDict({
            name: GripperHead(len(dims), 0 if name == "path" else self.latent_dim, self.n_fingers, self.n_obs_steps, head_hidden, head_dropout)
            for name, dims in self.head_dims.items()
        })
        self.gripper_output = "full"  # evaluation switch, see above
        self.last_metrics: Dict[str, float] = {}

    # ------------------------------------------------------------------ shared pieces

    def _encode(self, nobs):
        this_nobs = dict_apply(nobs, lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        cond = self.obs_projector(self.obs_encoder(this_nobs).reshape(nobs["agent_pos"].shape[0], -1))
        history = nobs["agent_pos"][:, : self.n_obs_steps]
        if self.history_noise_std > 0:
            history = history + torch.randn_like(history) * self.history_noise_std
        return self.history_action_encoder(history), cond

    def _generate(self, z0, cond):
        return self.flow_matcher.sample(
            self.flow_net, shape=z0.shape, device=z0.device, start=z0, num_steps=self.num_sampling_steps, global_cond=cond
        )

    def _gripper_logits(self, name, agent_pos, nobs, path, cond):
        """
        path: normalized action chunk of A2A. Everything a gripper network reads is detached. The networks are tiny and run in full
        precision, also where the rest of the training is fp16.
        """
        dims = self.head_dims[name]
        now = self.normalizer["action"].normalize(agent_pos[:, self.n_obs_steps - 1])[..., dims]
        fingers = nobs["agent_pos"][:, : self.n_obs_steps, self.finger_dims]
        with torch.autocast(path.device.type, enabled=False):
            return self.heads[name](path.detach()[..., dims].float(), now.float(), fingers.float(), cond.detach().float())

    # ------------------------------------------------------------------ training

    def compute_loss(self, batch):
        assert "valid_mask" not in batch
        fs, fe = self.n_obs_steps - 1, self.n_obs_steps - 1 + self.n_action_steps
        nobs = self.normalizer.normalize(batch["obs"])
        future = self.normalizer["action"].normalize(batch["action"])[:, fs:fe]

        # A2A, loss by loss as in A2AImagePolicy (its contrastive terms have weight 0 in every config of this project)
        z0, cond = self._encode(nobs)
        z1 = self.action_encoder(future)
        loss, _ = self.flow_matcher.compute_loss(self.flow_net, target=z1, start=z0, global_cond=cond)
        m = {"flow_loss": loss.item()}
        z1_hat = self._generate(z0, cond)
        path = self.action_decoder(z1_hat)
        cons, rec, enc = F.mse_loss(z1_hat, z1), F.l1_loss(path, future), F.l1_loss(self.action_decoder(z1), future)
        loss = loss + self.consistency_weight * cons + self.action_ae["flow_recon_weight"] * rec + self.action_ae["enc_recon_weight"] * enc
        m.update(consistency_loss=cons.item(), flow_action_recon_loss=rec.item(), enc_action_recon_loss=enc.item())

        # gripper
        if self.gripper_labels == "motion":
            b = batch["gripper_closed"][:, fs:fe].long()
        else:  # unnormalized: the threshold is in joint units
            b = binarize(batch["action"][:, fs:fe, self.finger_idx])
        for name in self.heads:
            logits = self._gripper_logits(name, batch["obs"]["agent_pos"], nobs, path, cond)
            bce = F.binary_cross_entropy_with_logits(logits, b.float())
            loss = loss + bce
            m[f"{name}_loss"], m[f"{name}_acc"] = bce.item(), ((logits > 0).long() == b).float().mean().item()
        self.last_metrics = m
        return loss

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        z0, cond = self._encode(nobs)
        path = self.action_decoder(self._generate(z0, cond))
        action = self.normalizer["action"].unnormalize(path).float()
        if self.gripper_output == "flow":
            return {"action": action, "action_pred": action}
        logits = self._gripper_logits(self.gripper_output, obs_dict["agent_pos"], nobs, path, cond)
        b = (logits > 0).long()
        action[..., self.finger_dims] = finger_targets(b, self.n_fingers).to(action)
        return {"action": action, "action_pred": action, "gripper_cmd": b, "gripper_prob": torch.sigmoid(logits)}
