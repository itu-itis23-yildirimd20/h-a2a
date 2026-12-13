"""
Rare-event oversampling for H-A2A and A2A+OS (proposal, Sec. IV.3).

Training windows whose chunk contains a gripper switch are drawn rho times more often.
Drop-in replacement for default_runner.BatchSampler / create_dataloader: same batch size,
same number of batches per epoch, so 250 batches x 32 per epoch stays unchanged.
Use it for the TRAIN loader only; validation keeps the released uniform loader.
"""

from __future__ import annotations

from typing import Dict, Iterator, Optional

import numpy as np
from torch.utils.data import DataLoader

from .labels import event_statistics, oversampling_probs, window_event_labels_np


class WeightedBatchSampler:
    """Yields index arrays of length batch_size, drawn i.i.d. (with replacement) from probs."""

    def __init__(
        self,
        probs: np.ndarray,
        batch_size: int,
        num_batch: Optional[int] = None,
        seed: int = 0,
    ):
        probs = np.asarray(probs, dtype=np.float64)
        assert probs.ndim == 1 and np.all(probs >= 0) and probs.sum() > 0
        self.probs = probs / probs.sum()
        self.data_size = len(probs)
        self.batch_size = batch_size
        self.num_batch = num_batch if num_batch is not None else self.data_size // batch_size
        assert self.num_batch > 0, "fewer windows than one batch"
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[np.ndarray]:
        for _ in range(self.num_batch):
            yield self.rng.choice(self.data_size, size=self.batch_size, replace=True, p=self.probs)

    def __len__(self) -> int:
        return self.num_batch


def compute_window_labels(dataset, n_obs_steps: int = 8, chunk: int = 8) -> Dict[str, np.ndarray]:
    """Event labels for every window of a RobotImageDataset (reads only the action column)."""
    sampler = dataset.sampler
    return window_event_labels_np(
        action=sampler.replay_buffer["action"][:],
        indices=sampler.indices,
        sequence_length=sampler.sequence_length,
        n_obs_steps=n_obs_steps,
        chunk=chunk,
    )


def create_oversampled_dataloader(
    dataset,
    *,
    rho: float,
    batch_size: int,
    num_workers: int = 0,
    persistent_workers: bool = False,
    seed: int = 0,
    n_obs_steps: int = 8,
    chunk: int = 8,
    verbose: bool = True,
    **_unused,
) -> DataLoader:
    """
    Same contract as default_runner.create_dataloader (batches are index arrays handled by
    RobotImageDataset.__getitem__), but windows with a switch get weight rho.
    rho = 1 gives uniform sampling with replacement (the RQ3 ablation).
    Extra keys of the dataloader config (shuffle, pin_memory) are accepted and ignored.
    """
    labels = compute_window_labels(dataset, n_obs_steps=n_obs_steps, chunk=chunk)
    probs = oversampling_probs(labels["k_star"] > 0, rho)
    if verbose:
        stats = event_statistics(labels, chunk=chunk)
        share = float(probs[labels["k_star"] > 0].sum())
        print(
            f"[h_a2a] windows={int(stats['n_windows'])} "
            f"no_switch={stats['frac_no_switch']:.3f} multi_switch={stats['frac_multi_switch']:.3f} "
            f"rho={rho} -> switch share per batch={share:.3f}"
        )

    batch_sampler = WeightedBatchSampler(probs, batch_size, seed=seed)

    def collate(x):
        assert len(x) == 1
        return x[0]

    return DataLoader(
        dataset,
        collate_fn=collate,
        sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=persistent_workers,
    )
