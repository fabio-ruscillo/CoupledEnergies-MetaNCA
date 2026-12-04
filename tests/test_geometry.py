"""Unit tests for spatial coordinates, border masks, and episode transforms."""

import torch

from ce_metanca.geometry import (
    GridTransform,
    coordinate_features,
    rule_coordinates,
    sample_episode_transform,
)


def test_coordinate_features_corners_and_border_mask():
    """Verify normalized coordinates span [-1, 1] and border mask marks perimeter."""
    feats = coordinate_features(3, 3)
    assert feats.shape == (3, 3, 3)
    assert feats[0, 0, 0].item() == -1.0
    assert feats[0, 2, 2].item() == 1.0
    assert feats[2, 1, 1].item() == 0.0
    assert feats[2, 0, 0].item() == 1.0


def test_singleton_axis_centers_coordinate_at_zero():
    """Verify a 1x1 grid places its normalized coordinates at (0, 0) on the border."""
    feats = coordinate_features(1, 1)
    assert feats[0, 0, 0].item() == 0.0
    assert feats[1, 0, 0].item() == 0.0
    assert feats[2, 0, 0].item() == 1.0


def test_rule_coordinates_span_unit_square():
    """Verify abstract rule coordinates cover [-1, 1]^2 cleanly."""
    coords = rule_coordinates(2)
    expected = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    torch.testing.assert_close(coords, expected)


def test_grid_transform_preserves_background_zero():
    """Verify sampled episode augmentations always keep background color 0 fixed."""
    gen = torch.Generator().manual_seed(1)
    transform = sample_episode_transform(10, generator=gen)
    assert transform.palette[0] == 0
    assert sorted(transform.palette) == list(range(10))


def test_grid_transform_rotates_and_relabels_consistently():
    """Verify a 90-degree turn and palette map move pixels to expected locations."""
    grid = torch.tensor([[0, 1], [2, 0]])
    transform = GridTransform(quarter_turns=1, palette=(0, 5, 8))
    out = transform.apply(grid)
    expected = torch.tensor([[5, 0], [0, 8]])
    assert torch.equal(out, expected)
