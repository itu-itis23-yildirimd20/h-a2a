"""
Gripper event labels for H-A2A.

Conventions (match the released A2A code and the proposal):

    action vector a_t = (q_t, u_t), q_t in R^7 arm joint targets, u_t in R^2 finger targets
    b_t = 1 (closed) if the first finger target u_t[0] < 0.02, else 0 (open)
          0.02 is the midpoint of open (0.04) and closed (0.0).

    Layout in RoboVerse's joint_pos data: joints sorted by name, so the 9-d vector is
        [panda_finger_joint1, panda_finger_joint2, panda_joint1, ..., panda_joint7]
    i.e. fingers at indices 0 and 1, arm at 2..8 (checked on the MuJoCo Pick-Place Bowl demos).

    A training window has horizon T = 16 with n_obs_steps = 8:

        index:   0  ...  6      7     ...   14     15
        action: a_{t-7} a_{t-1}  a_t  ...  a_{t+7}  (unused)

    future chunk  = action[7:15] = [a_t, ..., a_{t+7}]     (chunk steps i = 1..H, H = 8)
    b_{t-1}       = b(action[6])                            (last executed command)

    Event label (proposal, Sec. IV.2):
        k* = min{ i in 1..H : b_{t+i-1} != b_{t-1} },   or 0 if no such i.

    Executed gripper chunk (proposal, Eq. 1):
        b_hat_{t+i-1} = b_{t-1}       if i < k_hat or k_hat = 0
                        1 - b_{t-1}   if i >= k_hat

Torch functions are used inside the policy (batched, on GPU).
NumPy functions are used once on the replay buffer (oversampling, statistics).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

FINGER_IDX = 0  # first finger target in the 9-d action (RoboVerse order: fingers first)
OPEN_VALUE = 0.04
CLOSED_VALUE = 0.0
THRESHOLD = 0.02  # midpoint of OPEN_VALUE and CLOSED_VALUE

N_OBS_STEPS = 8
CHUNK = 8  # H


# ---------------------------------------------------------------------------
# Torch (policy time)
# ---------------------------------------------------------------------------

def binarize(finger: torch.Tensor, threshold: float = THRESHOLD) -> torch.Tensor:
    """Finger target(s) -> binary command, 1 = closed. Keeps the input shape."""
    return (finger < threshold).long()


def event_labels(
    actions: torch.Tensor,
    n_obs_steps: int = N_OBS_STEPS,
    chunk: int = CHUNK,
    finger_idx: int = FINGER_IDX,
    threshold: float = THRESHOLD,
    executed_prev: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        actions: UNNORMALIZED actions of a window, shape (B, T, D), T >= n_obs_steps - 1 + chunk.
            Use batch["action"], never the normalized actions: the 0.02 threshold is in joint units.
        executed_prev: (B,) b_{t-1} when the command that was executed differs from the label (disturbed replays)
    Returns:
        k_star: (B,) long in {0, ..., chunk}; 0 = no switch in the chunk
        b_prev: (B,) long in {0, 1}; last executed command b_{t-1}
    """
    fs = n_obs_steps - 1
    assert fs >= 1, "need at least one action before the chunk for b_{t-1}"
    assert actions.shape[1] >= fs + chunk, f"window too short: {actions.shape[1]} < {fs + chunk}"

    b = binarize(actions[:, : fs + chunk, finger_idx], threshold)  # (B, fs+chunk)
    b_prev = b[:, fs - 1] if executed_prev is None else executed_prev.long().to(b.device)
    diff = b[:, fs : fs + chunk] != b_prev[:, None]  # (B, chunk)
    has_switch = diff.any(dim=1)
    first = diff.long().argmax(dim=1) + 1  # argmax returns the first maximum
    k_star = torch.where(has_switch, first, torch.zeros_like(first))
    return k_star, b_prev


def decode_events(k: torch.Tensor, b_prev: torch.Tensor, chunk: int = CHUNK) -> torch.Tensor:
    """Eq. (1): event index + last command -> binary gripper chunk, shape (B, chunk)."""
    i = torch.arange(1, chunk + 1, device=k.device)[None, :]  # (1, chunk)
    flip = (k[:, None] > 0) & (i >= k[:, None])
    b_prev = b_prev[:, None].long()
    return torch.where(flip, 1 - b_prev, b_prev)


def event_decision(logits: torch.Tensor, rho: float = 4.0) -> torch.Tensor:
    """
    Inference rule of the event head.

    Oversampling switch windows rho times multiplies the switch/no-switch odds by rho,
    so the model's p'(switch) > rho / (1 + rho) is equivalent to the data posterior
    p(switch) > 0.5. Use rho = 1 for a model trained without oversampling.

    Args:
        logits: (B, chunk + 1); class 0 = no switch, class k = first switch at chunk step k
    Returns:
        k_hat: (B,) long in {0, ..., chunk}
    """
    p = torch.softmax(logits.float(), dim=-1)
    switch = (1.0 - p[:, 0]) > rho / (1.0 + rho)
    k_best = p[:, 1:].argmax(dim=-1) + 1
    return torch.where(switch, k_best, torch.zeros_like(k_best))


def finger_targets(b: torch.Tensor, n_fingers: int = 2) -> torch.Tensor:
    """Binary command (..., ) -> finger targets (..., n_fingers): closed -> 0.0, open -> 0.04."""
    val = torch.where(
        b.bool(),
        torch.full_like(b, CLOSED_VALUE, dtype=torch.float32),
        torch.full_like(b, OPEN_VALUE, dtype=torch.float32),
    )
    return val[..., None].expand(*b.shape, n_fingers).contiguous()


# ---------------------------------------------------------------------------
# NumPy (replay buffer time)
# ---------------------------------------------------------------------------

def window_positions(indices: np.ndarray, sequence_length: int) -> np.ndarray:
    """
    Buffer row of every window position, reproducing SequenceSampler padding exactly
    (positions before sample_start repeat the first row, after sample_end the last row).

    Args:
        indices: SequenceSampler.indices, (N, 4) = (buffer_start, buffer_end, sample_start, sample_end)
    Returns:
        (N, sequence_length) int array of buffer rows
    """
    indices = np.asarray(indices, dtype=np.int64)
    bs, be, ss = indices[:, 0:1], indices[:, 1:2], indices[:, 2:3]
    p = np.arange(sequence_length)[None, :]
    return np.clip(bs + (p - ss), bs, be - 1)


def window_event_labels_np(
    action: np.ndarray,
    indices: np.ndarray,
    sequence_length: int = 16,
    n_obs_steps: int = N_OBS_STEPS,
    chunk: int = CHUNK,
    finger_idx: int = FINGER_IDX,
    threshold: float = THRESHOLD,
) -> Dict[str, np.ndarray]:
    """
    Event labels for every window of a SequenceSampler, without loading images.

    Args:
        action: replay_buffer["action"], (N_rows, D), unnormalized
        indices: sampler.indices of the TRAIN sampler
    Returns dict with
        k_star:     (N,) first switch step in the chunk, 0 = none
        b_prev:     (N,) last executed command
        n_switches: (N,) number of command changes from b_{t-1} through the chunk
                    (>= 2 means the demo toggled more than once inside one chunk)
    """
    fs = n_obs_steps - 1
    rows = window_positions(indices, sequence_length)[:, : fs + chunk]  # (N, fs+chunk)
    b = (np.asarray(action)[:, finger_idx][rows] < threshold).astype(np.int64)
    b_prev = b[:, fs - 1]
    seq = b[:, fs - 1 : fs + chunk]  # b_{t-1}, b_t, ..., b_{t+H-1}
    changes = seq[:, 1:] != seq[:, :-1]
    diff = b[:, fs : fs + chunk] != b_prev[:, None]
    has = diff.any(axis=1)
    k_star = np.where(has, diff.argmax(axis=1) + 1, 0)
    return {"k_star": k_star, "b_prev": b_prev, "n_switches": changes.sum(axis=1)}


def oversampling_probs(switch_mask: np.ndarray, rho: float) -> np.ndarray:
    """Sampling probability per window: switch windows get weight rho, others 1."""
    w = np.where(np.asarray(switch_mask, dtype=bool), float(rho), 1.0)
    return w / w.sum()


def event_statistics(labels: Dict[str, np.ndarray], chunk: int = CHUNK) -> Dict[str, float]:
    """Summary used to check the proposal's numbers (97% / 88% of windows without a switch)."""
    k = labels["k_star"]
    n = len(k)
    out = {
        "n_windows": float(n),
        "frac_no_switch": float(np.mean(k == 0)) if n else float("nan"),
        "frac_multi_switch": float(np.mean(labels["n_switches"] >= 2)) if n else float("nan"),
        "frac_close": float(np.mean((k > 0) & (labels["b_prev"] == 0))) if n else float("nan"),
        "frac_open": float(np.mean((k > 0) & (labels["b_prev"] == 1))) if n else float("nan"),
    }
    hist = np.bincount(k, minlength=chunk + 1)
    for c in range(chunk + 1):
        out[f"k={c}"] = float(hist[c])
    return out
