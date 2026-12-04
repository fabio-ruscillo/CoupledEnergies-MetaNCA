"""Unit tests for rule dataset loading, batch counts, and disjoint episodes."""

import json

import numpy as np
import pytest
import torch

from ce_metanca.data import (
    count_epoch_batches,
    load_rule_dataset,
    sample_episodic_batches,
)


def _write_tiny_dataset(root):
    splits = {"train": ["r_train"], "validation": ["r_val"], "test": ["r_test"]}
    (root / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    for idx, rule_id in enumerate(("r_train", "r_val", "r_test")):
        rule_dir = root / "rules" / rule_id
        rule_dir.mkdir(parents=True)
        # 6 distinct pairs of 2x2 grids so support+query indices are unambiguous.
        inp = np.arange(24, dtype=np.int64).reshape(6, 2, 2) % 10
        out = (inp + idx + 1) % 10
        np.savez(rule_dir / "examples.npz", inputs=inp, outputs=out)


def test_load_rule_dataset_rejects_missing_splits_file(tmp_path):
    """Verify loading a folder without splits.json raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_rule_dataset(tmp_path)


def test_count_epoch_batches_matches_sampled_batch_length(tmp_path):
    """Verify exact closed-form batch count agrees with sample_episodic_batches."""
    _write_tiny_dataset(tmp_path)
    dataset = load_rule_dataset(tmp_path, num_colors=10)
    expected = count_epoch_batches(
        dataset, "train", support_shots=1, queries_per_episode=1, batch_size=2
    )
    batches = sample_episodic_batches(
        dataset,
        "train",
        support_shots=1,
        queries_per_episode=1,
        batch_size=2,
        generator=torch.Generator().manual_seed(1),
    )
    assert expected == 2
    assert len(batches) == expected


def test_sample_episodic_batches_keeps_support_and_query_disjoint(tmp_path):
    """Verify support and query slots within an episode never repeat the same pair."""
    _write_tiny_dataset(tmp_path)
    dataset = load_rule_dataset(tmp_path, num_colors=10)
    gen = torch.Generator().manual_seed(1)
    batches = sample_episodic_batches(
        dataset,
        "train",
        support_shots=1,
        queries_per_episode=2,
        batch_size=2,
        generator=gen,
        augment=False,
    )
    assert len(batches) == 1
    batch = batches[0]
    assert batch.support_inputs.shape == (2, 1, 2, 2)
    assert batch.query_inputs.shape == (2, 2, 2, 2)
    # Since all 6 input pairs in r_train are distinct, support and queries must differ.
    for ep in range(2):
        sx = batch.support_inputs[ep, 0]
        assert not torch.equal(sx, batch.query_inputs[ep, 0])
        assert not torch.equal(sx, batch.query_inputs[ep, 1])


def test_episodes_per_rule_caps_sampled_episodes_and_casts_to_int64(tmp_path):
    """Verify compact uint8 storage and episodes_per_rule cap produce int64 batches."""
    _write_tiny_dataset(tmp_path)
    dataset = load_rule_dataset(tmp_path, num_colors=10)
    assert dataset.inputs["r_train"].dtype == torch.uint8
    expected = count_epoch_batches(
        dataset,
        "train",
        support_shots=1,
        queries_per_episode=1,
        batch_size=2,
        episodes_per_rule=1,
    )
    batches = sample_episodic_batches(
        dataset,
        "train",
        support_shots=1,
        queries_per_episode=1,
        batch_size=2,
        generator=torch.Generator().manual_seed(3),
        augment=False,
        episodes_per_rule=1,
    )
    assert expected == 1
    assert len(batches) == 1
    assert batches[0].support_inputs.shape == (1, 1, 2, 2)
    assert batches[0].support_inputs.dtype == torch.int64
