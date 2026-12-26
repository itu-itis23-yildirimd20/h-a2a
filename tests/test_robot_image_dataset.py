"""The training batches of the image experiments carry the gripper commands that the finger motion of whole episodes shows."""

import numpy as np
import pytest
import torch

zarr = pytest.importorskip("zarr")
pytest.importorskip("numba")

from roboverse_learn.il.datasets.robot_image_dataset import RobotImageDataset  # noqa: E402

T, CLOSE, OPEN = 40, 12, 30


def test_labels_are_aligned_with_the_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)  # needs a GPU
    fingers = np.full((T, 2), 0.04, np.float32)
    fingers[CLOSE:OPEN] = 0.025  # a wide object, held: the 0.02 rule would never read "closed"
    action = np.concatenate([fingers, np.arange(T, dtype=np.float32)[:, None].repeat(7, 1)], 1)  # joints = step number
    root = zarr.group(str(tmp_path / "x.zarr"))
    data = root.create_group("data")
    for key, value in (("head_camera", np.zeros((2 * T, 3, 4, 4), np.uint8)), ("state", np.tile(action, (2, 1))), ("action", np.tile(action, (2, 1)))):
        data.create_dataset(key, data=value)
    root.create_group("meta").create_dataset("episode_ends", data=np.array([T, 2 * T]))
    windows = 2 * (T - 16 + 7 + 7 + 1)
    ds = RobotImageDataset(str(tmp_path / "x.zarr"), horizon=16, pad_before=7, pad_after=7, batch_size=windows)
    batch = ds.postprocess(ds[np.arange(windows)], "cpu")
    step = batch["action"][..., 2]
    torch.testing.assert_close(batch["gripper_closed"], ((step >= CLOSE) & (step < OPEN)).long())
