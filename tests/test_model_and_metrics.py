import numpy as np
import pytest
import torch

from model import BaseUNet, DeepSupervisionUNet
from utils import (
    HierarchicalConsistencyLoss,
    compute_per_class_metrics,
    seed_everything,
)


def test_model_output_shapes():
    inputs = torch.randn(2, 1, 32, 32)

    baseline = BaseUNet(n_channels=1, n_classes=3, start_filts=2).eval()
    with torch.no_grad():
        baseline_output = baseline(inputs)
    assert baseline_output.shape == (2, 3, 32, 32)

    hierarchical = DeepSupervisionUNet(
        n_channels=1,
        start_filts=2,
        use_guidance=True,
    ).eval()
    with torch.no_grad():
        outputs = hierarchical(inputs)
    assert [tuple(output.shape) for output in outputs] == [
        (2, 2, 32, 32),
        (2, 3, 32, 32),
        (2, 3, 32, 32),
    ]


def test_hierarchical_loss_accepts_each_levels_true_class_count():
    outputs = (
        torch.randn(1, 2, 16, 16, requires_grad=True),
        torch.randn(1, 3, 16, 16, requires_grad=True),
        torch.randn(1, 3, 16, 16, requires_grad=True),
    )
    targets = (
        torch.randint(0, 2, (1, 16, 16)),
        torch.randint(0, 3, (1, 16, 16)),
        torch.randint(0, 3, (1, 16, 16)),
    )
    loss, level_losses = HierarchicalConsistencyLoss()(outputs, targets)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(item) for item in level_losses)
    loss.backward()


def test_hierarchical_loss_defaults_match_documented_training_weights():
    criterion = HierarchicalConsistencyLoss()
    assert criterion.weights == (0.2, 0.5, 1.0)

    with pytest.raises(ValueError, match="exactly three"):
        HierarchicalConsistencyLoss(weights=(0.2, 1.0))
    with pytest.raises(ValueError, match="non-negative"):
        HierarchicalConsistencyLoss(consistency_weight=-1)


def test_l1_metrics_only_report_two_classes():
    logits = torch.tensor(
        [[[[5.0, -5.0], [5.0, -5.0]], [[-5.0, 5.0], [-5.0, 5.0]]]]
    )
    target = torch.tensor([[[0, 1], [0, 1]]])
    dice, iou = compute_per_class_metrics(logits, target, n_classes=2)
    assert set(dice) == {0, 1}
    assert set(iou) == {0, 1}
    assert dice == {0: 1.0, 1: 1.0}
    assert iou == {0: 1.0, 1: 1.0}

    with pytest.raises(ValueError, match="3 metric classes"):
        compute_per_class_metrics(logits, target, n_classes=3)


def test_seed_everything_is_reproducible():
    seed_everything(17)
    first_numpy = np.random.rand(4)
    first_torch = torch.rand(4)
    seed_everything(17)
    np.testing.assert_allclose(np.random.rand(4), first_numpy)
    torch.testing.assert_close(torch.rand(4), first_torch)
