"""Unit tests for the core of the Neural IOM code base.

Run from the repository root:  python -m pytest -q tests
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.functions.data_generator import DGPGenerator, elasticity_at_means
from src.functions.feature_impact import (neural_iom_elasticities, fnn_elasticity_at_point,
                                          pairwise_rank_agreement, spearman, cosine)
from src.functions.log_cobb_douglas_act_function import CobbDouglasLogActivationFunction
from src.functions.log_cobb_doulgas_neural_network_function import (
    LogCobbDouglasNeuralNetwork, LogSpaceMSELoss)
from src.functions.neural_network_function import FlexibleNeuralNetwork
from src.functions.training import fit


def _split(X, y):
    n = len(y)
    a, b = int(0.64 * n), int(0.8 * n)
    f = lambda Z: Z.astype(np.float32)
    y = y.reshape(-1, 1)
    return f(X[:a]), f(X[a:b]), f(X[b:]), f(y[:a]), f(y[a:b]), f(y[b:])


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
def test_truth_cobb_douglas_equals_alpha():
    rng = np.random.default_rng(0)
    X, _, mean_fn, alpha = DGPGenerator.cobb_douglas(5000, 4, rng)
    np.testing.assert_allclose(elasticity_at_means(mean_fn, X), alpha, atol=1e-6)


def test_truth_linear_and_distractors():
    rng = np.random.default_rng(1)
    X, _, mean_fn, beta = DGPGenerator.linear(5000, 3, rng, n_irrelevant=2)
    xb = X.mean(0)
    np.testing.assert_allclose(elasticity_at_means(mean_fn, X), beta * xb / (xb @ beta), atol=1e-6)
    assert np.all(elasticity_at_means(mean_fn, X)[3:] == 0)


def test_dynamic_features_positive():
    rng = np.random.default_rng(2)
    X = DGPGenerator.time_series_features(3000, 3, rng)
    assert X.min() > 0 and abs(X.mean() - 3) < 0.2


# ---------------------------------------------------------------------------
# Property 1: global elasticity = product of the layer matrices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("normalized", [0, 1])
def test_property1_product_equals_autograd(normalized):
    torch.manual_seed(0)
    net = nn.Sequential(CobbDouglasLogActivationFunction(3, 5, normalized),
                        CobbDouglasLogActivationFunction(5, 4, normalized),
                        CobbDouglasLogActivationFunction(4, 1, normalized))
    with torch.no_grad():
        for m in net:
            m.alphas.add_(0.3 * torch.randn_like(m.alphas))
            m.bias.add_(0.2 * torch.randn_like(m.bias))
    A = neural_iom_elasticities(net, normalized)
    for x in np.random.default_rng(3).uniform(0.1, 1, size=(5, 3)):
        e = fnn_elasticity_at_point(net, x)            # d ln y / d ln x by autograd
        np.testing.assert_allclose(e, A, rtol=1e-4, atol=1e-5)
    if normalized == 1:
        assert np.all(A >= 0) and abs(A.sum() - 1) < 1e-5   # Property 1(iii): CRS preserved


# ---------------------------------------------------------------------------
# Training loop: best state really restored
# ---------------------------------------------------------------------------
def test_fit_restores_best_state():
    torch.manual_seed(0)
    X = torch.randn(200, 2)
    y = X @ torch.tensor([[1.0], [-2.0]])
    Xv = torch.randn(50, 2)
    yv = Xv @ torch.tensor([[1.0], [-2.0]]) + 5.0      # validation shifted -> val loss rises
    model = nn.Linear(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    _, val_losses, best = fit(model, nn.MSELoss(), opt, X, y, Xv, yv,
                              epochs=300, early_stopping_patience=1000)
    with torch.no_grad():
        final = nn.MSELoss()(model(Xv), yv).item()
    assert final == pytest.approx(best, rel=1e-6)
    assert best == pytest.approx(min(val_losses), rel=1e-6)


# ---------------------------------------------------------------------------
# Models learn the DGPs
# ---------------------------------------------------------------------------
def test_fnn_reaches_noise_level_on_linear_dgp():
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    X, y, _, _ = DGPGenerator.linear(4000, 3, rng)
    data = _split(X, y)
    model, *_, test_loss, _, _ = FlexibleNeuralNetwork(*data, device=torch.device("cpu")).train_model(
        hidden_layers=[8], activation_fn=nn.Tanh, epochs=1500, early_stopping_patience=100,
        optimizer_kwargs={"lr": 1e-2})
    assert test_loss < 0.0125                       # noise variance = 0.01


def test_neural_iom_recovers_cobb_douglas_elasticities():
    torch.manual_seed(0)
    rng = np.random.default_rng(5)
    X, y, _, alpha = DGPGenerator.cobb_douglas(4000, 3, rng)
    data = _split(X, np.log(y))
    model, *_ = LogCobbDouglasNeuralNetwork(*data, device=torch.device("cpu")).train_model(
        hidden_layers=[4, 3], loss_fn=LogSpaceMSELoss, normalized=0, epochs=3000,
        early_stopping_patience=200, optimizer_kwargs={"lr": 1e-2})
    np.testing.assert_allclose(neural_iom_elasticities(model, 0), alpha, atol=0.02)


def test_neural_iom_scale_invariance_of_elasticities():
    """Scaling the inputs inside the model must not change the elasticities."""
    torch.manual_seed(0)
    rng = np.random.default_rng(6)
    X, y, _, alpha = DGPGenerator.cobb_douglas(3000, 2, rng)
    data = _split(100 * X, np.log(y))
    model, *_ = LogCobbDouglasNeuralNetwork(*data, device=torch.device("cpu")).train_model(
        hidden_layers=[2], loss_fn=LogSpaceMSELoss, normalized=0, epochs=3000,
        early_stopping_patience=200, optimizer_kwargs={"lr": 1e-2})
    np.testing.assert_allclose(neural_iom_elasticities(model, 0), alpha, atol=0.02)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_metrics():
    assert pairwise_rank_agreement([0.5, 0.3, 0, 0], [0.4, 0.35, 0.1, 0.2]) == 1.0
    assert pairwise_rank_agreement([0.5, 0.3], [0.1, 0.2]) == 0.0
    assert np.isnan(pairwise_rank_agreement([0, 0], [1, 2]))
    assert np.isnan(spearman([1.0], [2.0]))
    assert cosine([1, 0], [0, 1]) == 0.0
