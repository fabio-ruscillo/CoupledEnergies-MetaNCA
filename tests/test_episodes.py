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


def test_permute_all_colors_permutes_zero_consistently_across_episode(tmp_path):
    """Verify full S_10 palette augmentation permutes color 0 identically."""
    splits = {"train": ["r_zero"], "validation": ["r_zero"], "test": ["r_zero"]}
    (tmp_path / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    rule_dir = tmp_path / "rules" / "r_zero"
    rule_dir.mkdir(parents=True)
    # Rule maps every 0 to 1 and leaves non-zero cells unchanged.
    inp = np.zeros((8, 2, 2), dtype=np.int64)
    inp[:, 0, 1] = 2
    out = np.where(inp == 0, 1, inp)
    np.savez(rule_dir / "examples.npz", inputs=inp, outputs=out)

    dataset = load_rule_dataset(tmp_path, num_colors=10)
    seen_nonzero_bg = False
    gen = torch.Generator().manual_seed(5)
    for _ in range(12):
        batches = sample_episodic_batches(
            dataset,
            "train",
            support_shots=2,
            queries_per_episode=2,
            batch_size=2,
            generator=gen,
            augment=True,
            permute_all_colors=True,
        )
        batch = batches[0]
        for ep in range(batch.support_inputs.shape[0]):
            # Most frequent color in support input (3 of 4 pixels) is transformed 0.
            s_vals, s_counts = batch.support_inputs[ep, 0].unique(return_counts=True)
            c0 = int(s_vals[s_counts.argmax()].item())
            if c0 != 0:
                seen_nonzero_bg = True
            # Query must use the exact same mapped colors c0 -> c1 as supports.
            s_target_vals = batch.support_targets[ep, 0][
                batch.support_inputs[ep, 0] == c0
            ]
            c1 = int(s_target_vals[0].item())
            q_in = batch.query_inputs[ep, 0]
            q_out = batch.query_targets[ep, 0]
            assert torch.all(q_out[q_in == c0] == c1)
    assert seen_nonzero_bg


def test_multiscale_rectangular_and_multishape_npz_bucketing(tmp_path):
    """Verify rectangular and multi-shape rules bucket without spatial padding."""
    splits = {
        "train": ["r_rect", "r_multi", "r_big"],
        "validation": ["r_rect", "r_multi"],
        "test": ["r_big"],
    }
    (tmp_path / "splits.json").write_text(json.dumps(splits), encoding="utf-8")

    # Rectangular 3x5 rule
    d_rect = tmp_path / "rules" / "r_rect"
    d_rect.mkdir(parents=True)
    inp_r = np.zeros((8, 3, 5), dtype=np.uint8)
    inp_r[:, 0, 0] = 3
    np.savez(d_rect / "examples.npz", inputs=inp_r, outputs=(inp_r + 1) % 10)

    # Multi-shape single rule directory: 4x4 and 3x5 sub-banks without pickle
    d_multi = tmp_path / "rules" / "r_multi"
    d_multi.mkdir(parents=True)
    s0 = np.ones((8, 4, 4), dtype=np.uint8)
    s1 = np.full((8, 3, 5), 2, dtype=np.uint8)
    np.savez(
        d_multi / "examples.npz",
        inputs_0=s0,
        outputs_0=s0 + 1,
        inputs_1=s1,
        outputs_1=s1 + 1,
    )

    # Larger 10x10 rule to check adaptive_batch_area scaling (area 100 vs ref 25 -> 1/4)
    d_big = tmp_path / "rules" / "r_big"
    d_big.mkdir(parents=True)
    big = np.zeros((16, 10, 10), dtype=np.uint8)
    np.savez(d_big / "examples.npz", inputs=big, outputs=big + 2)

    dataset = load_rule_dataset(tmp_path, num_colors=10)
    batches = sample_episodic_batches(
        dataset,
        "train",
        support_shots=2,
        queries_per_episode=2,
        batch_size=4,
        generator=torch.Generator().manual_seed(9),
        augment=True,
        permute_all_colors=True,
        dihedral_augment=True,
        adaptive_batch_area=25,
    )
    seen_shapes = set()
    for batch in batches:
        h, w = batch.support_inputs.shape[-2:]
        seen_shapes.add((h, w))
        assert batch.query_inputs.shape[-2:] == (h, w)
        if h * w == 100:
            # Area 100 with ref 25 scales batch_size=4 down to eff_bs=1.
            assert batch.support_inputs.shape[0] == 1
    # 3x5 rotated under D4 yields (3, 5) and (5, 3) buckets plus (4, 4) and (10, 10).
    assert (4, 4) in seen_shapes
    assert (10, 10) in seen_shapes
    assert (3, 5) in seen_shapes or (5, 3) in seen_shapes


def test_one_scale_per_rule_samples_single_scale_per_epoch_and_rotates(tmp_path):
    """Verify one_scale_per_rule draws 1 resolution per rule per epoch and rotates."""
    splits = {"train": ["r_a", "r_b"], "validation": ["r_a"], "test": ["r_a"]}
    (tmp_path / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    for name in ("r_a", "r_b"):
        rdir = tmp_path / "rules" / name
        rdir.mkdir(parents=True)
        np.savez(
            rdir / "examples.npz",
            inputs_0=np.zeros((8, 4, 4), dtype=np.uint8),
            outputs_0=np.ones((8, 4, 4), dtype=np.uint8),
            inputs_1=np.zeros((8, 4, 6), dtype=np.uint8),
            outputs_1=np.ones((8, 4, 6), dtype=np.uint8),
            inputs_2=np.zeros((8, 6, 6), dtype=np.uint8),
            outputs_2=np.ones((8, 6, 6), dtype=np.uint8),
        )

    ds = load_rule_dataset(tmp_path, num_colors=5)
    gen = torch.Generator().manual_seed(17)
    visited_subbanks: set[str] = set()
    for _ in range(12):
        batches = sample_episodic_batches(
            ds,
            "train",
            support_shots=2,
            queries_per_episode=2,
            batch_size=8,
            generator=gen,
            episodes_per_rule=1,
            one_scale_per_rule=True,
        )
        epoch_rids = [rid for b in batches for rid in b.rule_ids]
        assert len(epoch_rids) == 2
        assert {r.split("@", 1)[0] for r in epoch_rids} == {"r_a", "r_b"}
        visited_subbanks.update(epoch_rids)

    # Across 12 epochs all 3 scales of at least one rule must be visited.
    assert len(visited_subbanks) >= 5
