"""Tests for H-A2A gripper event labels and oversampling.  Run:  python -m pytest tests -q"""

import numpy as np
import pytest
import torch

from roboverse_learn.il.policies.h_a2a.labels import (
    CHUNK,
    FINGER_IDX,
    N_OBS_STEPS,
    binarize,
    decode_events,
    event_decision,
    event_labels,
    event_statistics,
    finger_targets,
    oversampling_probs,
    window_event_labels_np,
    window_positions,
)
from roboverse_learn.il.policies.h_a2a.sampling import WeightedBatchSampler

T = 16
FS = N_OBS_STEPS - 1  # index of a_t in the window (7)


def make_window(closed_from=None, open_from=None, T=T, D=9):
    """One window (T, D). Fingers open (0.04) by default; closed (0.0) from index closed_from,
    open again from index open_from."""
    a = np.zeros((T, D), dtype=np.float32)
    a[:, 0:2] = 0.04
    if closed_from is not None:
        a[closed_from:, 0:2] = 0.0
    if open_from is not None:
        a[open_from:, 0:2] = 0.04
    return a


def labels_of(*windows):
    k, b = event_labels(torch.from_numpy(np.stack(windows)))
    return k.tolist(), b.tolist()


# --------------------------------------------------------------------------- binarize

def test_binarize_threshold():
    x = torch.tensor([0.0, 0.0199, 0.02, 0.03, 0.04])
    assert binarize(x).tolist() == [1, 1, 0, 0, 0]


# --------------------------------------------------------------------------- k*

@pytest.mark.parametrize(
    "closed_from, k_expected",
    [
        (None, 0),        # never closes
        (FS, 1),          # closes at a_t        -> chunk step 1
        (FS + 2, 3),      # closes at a_{t+2}    -> chunk step 3
        (FS + 7, 8),      # closes at a_{t+7}    -> last chunk step
        (FS + 8, 0),      # closes after the chunk (index 15) -> not in this chunk
        (FS - 1, 0),      # already closed at a_{t-1}: b_prev = 1, no change inside
        (0, 0),           # closed the whole window
    ],
)
def test_k_star_close(closed_from, k_expected):
    k, _ = labels_of(make_window(closed_from=closed_from))
    assert k == [k_expected]


def test_b_prev():
    _, b = labels_of(make_window(), make_window(closed_from=FS - 1), make_window(closed_from=FS))
    assert b == [0, 1, 0]


def test_release_event():
    # closed before the chunk, opens at a_{t+4} -> chunk step 5, b_prev = 1
    k, b = labels_of(make_window(closed_from=0, open_from=FS + 4))
    assert k == [5] and b == [1]


def test_first_switch_wins():
    # closes at step 2, opens again at step 5: label is the FIRST switch
    k, b = labels_of(make_window(closed_from=FS + 1, open_from=FS + 4))
    assert k == [2] and b == [0]


def test_human_ramp_counts_once():
    # Pick-Place Bowl style ramp 0.04 -> 0 over 8 steps; crosses 0.02 exactly once
    a = make_window()
    ramp = np.linspace(0.04, 0.0, 8, dtype=np.float32)
    a[FS + 1 : FS + 9, 0:2] = ramp[:, None]
    a[FS + 9 :, 0:2] = 0.0
    k, _ = labels_of(a)
    first_closed = FS + 1 + int(np.argmax(ramp < 0.02))
    assert k == [first_closed - FS + 1]


def test_window_too_short_raises():
    with pytest.raises(AssertionError):
        event_labels(torch.zeros(2, FS + CHUNK - 1, 9))


# --------------------------------------------------------------------------- Eq. (1)

@pytest.mark.parametrize("closed_from", [None, FS, FS + 3, FS + 7, FS - 1])
def test_decode_reconstructs_single_switch_chunk(closed_from):
    a = torch.from_numpy(make_window(closed_from=closed_from))[None]
    k, b_prev = event_labels(a)
    target = binarize(a[0, FS : FS + CHUNK, FINGER_IDX])
    assert decode_events(k, b_prev)[0].tolist() == target.tolist()


def test_decode_examples():
    k = torch.tensor([0, 3, 1, 8, 2])
    b = torch.tensor([0, 0, 0, 1, 1])
    out = decode_events(k, b).tolist()
    assert out[0] == [0] * 8
    assert out[1] == [0, 0, 1, 1, 1, 1, 1, 1]
    assert out[2] == [1] * 8
    assert out[3] == [1] * 7 + [0]
    assert out[4] == [1, 0, 0, 0, 0, 0, 0, 0]


def test_at_most_one_switch_per_chunk():
    k = torch.arange(0, CHUNK + 1).repeat(2)
    b = torch.tensor([0] * (CHUNK + 1) + [1] * (CHUNK + 1))
    seq = torch.cat([b[:, None], decode_events(k, b)], dim=1)
    n_changes = (seq[:, 1:] != seq[:, :-1]).sum(dim=1)
    assert n_changes.max().item() <= 1


# --------------------------------------------------------------------------- inference rule

def _logits_from_probs(p):
    return torch.log(torch.tensor(p, dtype=torch.float32))


def test_decision_switch_when_above_threshold():
    # p(0) = 0.15 -> 1 - p0 = 0.85 > 0.8, best k = 3
    p = [[0.15, 0.05, 0.10, 0.40, 0.10, 0.05, 0.05, 0.05, 0.05]]
    assert event_decision(_logits_from_probs(p), rho=4).tolist() == [3]


def test_decision_no_switch_below_threshold():
    # p(0) = 0.25 -> 0.75 < 0.8
    p = [[0.25, 0.05, 0.10, 0.35, 0.10, 0.05, 0.05, 0.03, 0.02]]
    assert event_decision(_logits_from_probs(p), rho=4).tolist() == [0]


def test_decision_rho1_uses_half():
    p = [[0.45, 0.05, 0.30, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02]]
    assert event_decision(_logits_from_probs(p), rho=1).tolist() == [2]
    assert event_decision(_logits_from_probs(p), rho=4).tolist() == [0]


def test_threshold_undoes_oversampling_prior():
    # true posterior p_switch; oversampling multiplies the odds by rho.
    # Rule on the oversampled model must equal "true p_switch > 0.5".
    rho = 4.0
    for p_true in np.linspace(0.05, 0.95, 19):
        if abs(p_true - 0.5) < 1e-9:
            continue
        odds = rho * p_true / (1 - p_true)
        p_model = odds / (1 + odds)
        logits = _logits_from_probs([[1 - p_model, p_model] + [1e-9] * (CHUNK - 1)])
        assert (event_decision(logits, rho=rho).item() > 0) == (p_true > 0.5)


def test_finger_targets():
    out = finger_targets(torch.tensor([[0, 1, 1]]))
    assert out.shape == (1, 3, 2)
    assert out[0, :, 0].tolist() == pytest.approx([0.04, 0.0, 0.0])


# --------------------------------------------------------------------------- replay buffer side

def reference_indices(episode_ends, sequence_length, pad_before, pad_after):
    """Pure-Python copy of utils.sampler.create_indices (no numba needed)."""
    idx = []
    for i, end in enumerate(episode_ends):
        start = 0 if i == 0 else episode_ends[i - 1]
        length = end - start
        for s in range(-pad_before, length - sequence_length + pad_after + 1):
            bs = max(s, 0) + start
            be = min(s + sequence_length, length) + start
            ss = bs - (s + start)
            se = sequence_length - ((s + sequence_length + start) - be)
            idx.append([bs, be, ss, se])
    return np.array(idx)


def reference_window(arr, row):
    """Same padding as SequenceSampler.sample_sequence."""
    bs, be, ss, se = row
    sample = arr[bs:be]
    out = np.zeros((T,) + arr.shape[1:], dtype=arr.dtype)
    out[:ss] = sample[0]
    out[se:] = sample[-1]
    out[ss:se] = sample
    return out


@pytest.fixture
def buffer():
    rng = np.random.default_rng(0)
    eps = []
    # (length, grasp step, release step or None): 3 grasps + 2 releases = 5 events
    for length, g, r in [(40, 10, 22), (55, 15, 30), (23, 9, None)]:
        a = rng.normal(size=(length, 9)).astype(np.float32) * 0.1
        a[:, 0:2] = 0.04
        a[g:, 0:2] = 0.0
        if r is not None:
            a[r:, 0:2] = 0.04
        eps.append(a)
    action = np.concatenate(eps)
    ends = np.cumsum([len(e) for e in eps])
    indices = reference_indices(ends, T, pad_before=N_OBS_STEPS - 1, pad_after=CHUNK - 1)
    return action, indices


def test_window_positions_match_sampler_padding(buffer):
    action, indices = buffer
    rows = window_positions(indices, T)
    for r, row in zip(rows, indices):
        np.testing.assert_array_equal(action[r], reference_window(action, row))


def test_numpy_labels_match_torch(buffer):
    action, indices = buffer
    lab = window_event_labels_np(action, indices, sequence_length=T)
    windows = torch.from_numpy(np.stack([reference_window(action, row) for row in indices]))
    k, b = event_labels(windows)
    np.testing.assert_array_equal(lab["k_star"], k.numpy())
    np.testing.assert_array_equal(lab["b_prev"], b.numpy())


def test_every_demo_switch_is_seen_at_all_chunk_steps(buffer):
    # each switch must appear with every label k = 1..8 exactly once per switch
    action, indices = buffer
    lab = window_event_labels_np(action, indices, sequence_length=T)
    n_events = 5  # 3 grasps + 2 releases in the fixture
    counts = np.bincount(lab["k_star"], minlength=CHUNK + 1)
    assert counts[1:].tolist() == [n_events] * CHUNK


def test_statistics(buffer):
    action, indices = buffer
    stats = event_statistics(window_event_labels_np(action, indices, sequence_length=T))
    assert stats["n_windows"] == len(indices)
    assert 0 < stats["frac_no_switch"] < 1
    assert stats["frac_multi_switch"] == 0


# --------------------------------------------------------------------------- oversampling

def test_oversampling_probs_ratio():
    p = oversampling_probs(np.array([True, False, False, True]), rho=4)
    assert p.sum() == pytest.approx(1.0)
    assert p[0] / p[1] == pytest.approx(4.0)


def test_weighted_sampler_share():
    n, frac = 10_000, 0.1
    mask = np.zeros(n, dtype=bool)
    mask[: int(n * frac)] = True
    s = WeightedBatchSampler(oversampling_probs(mask, 4), batch_size=32, seed=0)
    assert len(s) == n // 32
    drawn = np.concatenate(list(s))
    expected = 4 * frac / (4 * frac + (1 - frac))  # 0.3077
    assert mask[drawn].mean() == pytest.approx(expected, abs=0.02)
    assert all(len(b) == 32 for b in s)


def test_weighted_sampler_rho1_uniform():
    mask = np.zeros(1000, dtype=bool)
    mask[:100] = True
    s = WeightedBatchSampler(oversampling_probs(mask, 1), batch_size=50, num_batch=400, seed=1)
    drawn = np.concatenate(list(s))
    assert mask[drawn].mean() == pytest.approx(0.1, abs=0.02)
