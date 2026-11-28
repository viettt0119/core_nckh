from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from eyegaze.adapters.torch_model import (  # noqa: E402
    LOG_VAR_LIMIT,
    EyeGazeNet,
    count_parameters,
    euclidean_loss,
    gaussian_nll,
    gaze_loss,
)
from eyegaze.config import GeometryFeatures, ModelConfig  # noqa: E402

pytestmark = pytest.mark.requires_torch


def _inputs(batch: int = 2, eye: int = 64, face: int = 64) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(0)
    return (
        torch.rand(batch, 3, eye, eye, generator=g),
        torch.rand(batch, 3, eye, eye, generator=g),
        torch.rand(batch, 3, face, face, generator=g),
        torch.rand(batch, 17, generator=g),
    )


def test_output_shapes() -> None:
    model = EyeGazeNet(ModelConfig(embedding_dim=32)).eval()
    out = model(*_inputs())
    assert out.gaze_cm.shape == (2, 2)
    assert out.log_var.shape == (2, 2)
    assert out.embedding.shape == (2, 32)
    assert out[0] is out.gaze_cm  # still a tuple for positional callers


@pytest.mark.parametrize("eye_size", [64, 96, 128])
def test_accepts_ablation_crop_sizes(eye_size: int) -> None:
    out = EyeGazeNet(ModelConfig()).eval()(*_inputs(eye=eye_size))
    assert out.gaze_cm.shape == (2, 2)


def test_disabled_face_tower_ignores_face_input() -> None:
    model = EyeGazeNet(ModelConfig(use_face=False)).eval()
    r, le, f, g = _inputs()
    a = model(r, le, f, g).gaze_cm
    b = model(r, le, torch.zeros_like(f), g).gaze_cm
    torch.testing.assert_close(a, b)


def test_geometry_none_ignores_geometry_and_no_pose_ignores_pose() -> None:
    r, le, f, g = _inputs()
    none_model = EyeGazeNet(ModelConfig(geometry=GeometryFeatures.NONE)).eval()
    torch.testing.assert_close(none_model(r, le, f, g)[0], none_model(r, le, f, g * 7)[0])

    no_pose = EyeGazeNet(ModelConfig(geometry=GeometryFeatures.NO_POSE)).eval()
    g2 = g.clone()
    g2[:, 12:15] += 1.0
    torch.testing.assert_close(no_pose(r, le, f, g)[0], no_pose(r, le, f, g2)[0])
    g3 = g.clone()
    g3[:, 0] += 1.0
    assert not torch.allclose(no_pose(r, le, f, g)[0], no_pose(r, le, f, g3)[0])


def test_geometry_stats_are_validated_and_clamped() -> None:
    model = EyeGazeNet(ModelConfig())
    model.set_geometry_stats(torch.zeros(17), torch.zeros(17))
    assert float(model.geometry_std.min()) > 0
    with pytest.raises(ValueError, match="shape"):
        model.set_geometry_stats(torch.zeros(3), torch.ones(3))


def test_euclidean_loss_value_and_finite_gradient_at_zero() -> None:
    pred = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    # Mean of 5 and ~0 (sqrt(eps) = 1e-3 keeps the zero-error row differentiable).
    assert float(euclidean_loss(pred, torch.zeros(2, 2))) == pytest.approx(2.5, abs=1e-3)
    at_target = torch.zeros(1, 2, requires_grad=True)
    euclidean_loss(at_target, torch.zeros(1, 2)).backward()
    assert at_target.grad is not None
    assert bool(torch.isfinite(at_target.grad).all())


def test_backward_reaches_every_trainable_parameter() -> None:
    model = EyeGazeNet(ModelConfig()).train()
    out = model(*_inputs(batch=4))
    gaze_loss(out, torch.zeros_like(out.gaze_cm), uncertainty_weight=0.1).total.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert missing == []


def test_model_is_mobile_sized() -> None:
    assert count_parameters(EyeGazeNet(ModelConfig())) < 2_000_000


def test_can_overfit_a_tiny_batch() -> None:
    """Sanity check of the whole forward/backward path: 8 samples must be memorized."""
    torch.manual_seed(0)
    model = EyeGazeNet(ModelConfig(width=0.5, dropout=0.0)).train()
    inputs = _inputs(batch=8)
    target = torch.randn(8, 2) * 3
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    with torch.no_grad():
        initial = float(euclidean_loss(model(*inputs)[0], target))
    for _ in range(150):
        optimizer.zero_grad()
        loss = euclidean_loss(model(*inputs)[0], target)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final = float(euclidean_loss(model(*inputs)[0], target))
    assert final < 0.3 * initial


def test_log_variance_is_bounded() -> None:
    model = EyeGazeNet(ModelConfig()).eval()
    with torch.no_grad():
        for p in model.uncertainty_head.parameters():
            p.mul_(1000.0)  # force extreme raw outputs
    lv = model(*_inputs()).log_var
    assert float(lv.abs().max()) <= LOG_VAR_LIMIT


def test_gaussian_nll_matches_closed_form() -> None:
    mean = torch.zeros(1, 2)
    target = torch.tensor([[1.0, 2.0]])
    log_var = torch.tensor([[0.0, 2.0]])
    expected = 0.5 * ((1.0 / 1.0 + 0.0) + (4.0 * torch.exp(torch.tensor(-2.0)).item() + 2.0))
    assert float(gaussian_nll(mean, log_var, target)) == pytest.approx(expected, rel=1e-6)


def test_uncertainty_term_cannot_change_gaze_features_when_detached() -> None:
    """ADR-0011: with the default detach, the NLL gradient reaches only the variance head."""
    model = EyeGazeNet(ModelConfig()).train()
    out = model(*_inputs(batch=4))
    gaze_loss(out, torch.randn(4, 2), uncertainty_weight=1.0).nll.backward()
    for name, p in model.named_parameters():
        touched = p.grad is not None and bool(p.grad.abs().sum() > 0)
        assert touched == name.startswith("uncertainty_head"), name

    attached = EyeGazeNet(ModelConfig(uncertainty_detach=False)).train()
    out = attached(*_inputs(batch=4))
    gaze_loss(out, torch.randn(4, 2), uncertainty_weight=1.0).nll.backward()
    assert attached.fusion[0].weight.grad is not None


def test_variance_head_learns_noise_level() -> None:
    """Samples with larger residuals must end up with larger predicted variance."""
    torch.manual_seed(0)
    model = EyeGazeNet(ModelConfig(width=0.5, dropout=0.0)).train()
    inputs = _inputs(batch=8)
    noise = torch.tensor([0.1] * 4 + [3.0] * 4)[:, None]
    optimizer = torch.optim.Adam(model.uncertainty_head.parameters(), lr=1e-2)
    with torch.no_grad():
        target = model(*inputs).gaze_cm + noise * torch.tensor([1.0, -1.0])
    for _ in range(300):
        optimizer.zero_grad()
        gaze_loss(model(*inputs), target, uncertainty_weight=1.0).nll.backward()
        optimizer.step()
    with torch.no_grad():
        lv = model(*inputs).log_var.mean(dim=1)
    assert float(lv[4:].min()) > float(lv[:4].max())
