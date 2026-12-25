"""Observation encoder of the state-based study (scripts/h_a2a/state_study.py): object poses instead of camera images."""

import torch
import torch.nn as nn

from roboverse_learn.il.utils.vision.multi_image_obs_encoder import MultiImageObsEncoder


class ObjectObsEncoder(MultiImageObsEncoder):
    """
    MultiImageObsEncoder that sends the key "objects" through an MLP, which takes the place of the ResNet. Without it the
    poses reach the flow network through linear layers only, and a policy cannot learn to reach for objects at varying places.
    """

    def __init__(self, shape_meta, hidden_dim: int = 256, out_dim: int = 256, **kwargs):
        super().__init__(shape_meta, **kwargs)
        dim = shape_meta["obs"]["objects"]["shape"][0]
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, out_dim), nn.Mish(),
        )  # fmt: skip

    def forward(self, obs_dict):
        rest = [obs_dict[k] for k in self.low_dim_keys if k != "objects"]
        return torch.cat([self.mlp(obs_dict["objects"]), *rest], dim=-1)
