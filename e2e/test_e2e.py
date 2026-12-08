"""Unit tests for the E2E Task 2h code. Run from the e2e folder:  python -m pytest -q"""

import numpy as np
import pytest
import torch

from data import _to_uint8, augment, make_splits, preprocess
from finetune import mass_metrics
from model import (Backbone, GlobalSoftmaxAttention, JetModel, LinearAttention, MIMModel, WindowAttention,
                   recalibrate_bn)
from pretrain import energy_mask


def test_linear_attention_matches_explicit_formula():
    torch.manual_seed(0)
    la = LinearAttention(32, 4).eval()
    x = torch.randn(2, 49, 32)
    b, n, c = x.shape
    q, k, v = la.qkv(x).reshape(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4)
    a = torch.relu(q) @ torch.relu(k).transpose(-2, -1)          # explicit N x N kernel
    ref = (a @ v) / a.sum(-1, keepdim=True).clamp(min=1.0)
    ref = la.proj(ref.transpose(1, 2).reshape(b, n, c))
    assert torch.allclose(la(x), ref, atol=1e-5)


def test_window_attention_with_one_window_is_global_attention():
    torch.manual_seed(0)
    wa, ga = WindowAttention(32, 4, window=5), GlobalSoftmaxAttention(32, 4)
    ga.load_state_dict(wa.state_dict())
    x = torch.randn(2, 25, 32)                                    # a 5 x 5 grid = one window
    assert torch.allclose(wa(x), ga(x), atol=1e-5)


def test_window_attention_is_local():
    """Changing one window must not change the output of another window."""
    torch.manual_seed(0)
    wa = WindowAttention(16, 2, window=5).eval()
    x = torch.randn(1, 100, 16)                                   # 10 x 10 grid, 4 windows
    y = x.clone().reshape(1, 10, 10, 16)
    y[:, :5, :5] += 1.0                                           # top-left window only
    a, b = wa(x).reshape(1, 10, 10, 16), wa(y.reshape(1, 100, 16)).reshape(1, 10, 10, 16)
    assert torch.allclose(a[:, 5:, :], b[:, 5:, :]) and torch.allclose(a[:, :5, 5:], b[:, :5, 5:])
    assert not torch.allclose(a[:, :5, :5], b[:, :5, :5])


@pytest.mark.parametrize("kind", ["l2vit", "softmax"])
def test_models_run(kind):
    m = JetModel(Backbone(kind, dim=32, depth=2, heads=2)).eval()
    lo, mz = m(torch.rand(3, 8, 125, 125))
    assert lo.shape == (3,) and mz.shape == (3,)
    mim = MIMModel(Backbone(kind, dim=32, depth=2, heads=2))
    loss = mim(torch.rand(2, 8, 125, 125), torch.rand(2, 625) < 0.5)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_backbone_weights_transfer_to_jet_model():
    mim = MIMModel(Backbone(dim=32, depth=2, heads=2))
    jm = JetModel(Backbone(dim=32, depth=2, heads=2))
    missing, unexpected = jm.backbone.load_state_dict(mim.backbone.state_dict(), strict=False)
    assert not missing and not unexpected


def test_energy_target_is_log_patch_energy_per_channel():
    mim = MIMModel(Backbone(dim=32, depth=2, heads=2), target="energy")
    img = torch.zeros(2, 8, 125, 125)
    img[0, 3, 5:10, 0:5] = 0.5                                    # patch (1, 0), channel 3: 25 x 0.5
    img[1, 0, 0, 0] = 1.0                                         # one pixel in patch (0, 0)
    t = mim.targets(img)
    assert t.shape == (2, 625, 8)
    assert torch.isclose(t[0, 25, 3], torch.log1p(torch.tensor(12.5)))
    assert torch.isclose(t[1, 0, 0], torch.log1p(torch.tensor(1.0)))
    assert t.sum() == t[0, 25, 3] + t[1, 0, 0]
    mask = torch.zeros(2, 625, dtype=torch.bool)
    mask[:, :10] = True
    loss = mim(img, mask)
    loss.backward()
    assert loss.ndim == 0 and torch.isfinite(loss) and mim.decoder.weight.grad is not None


def test_energy_mask_hides_signal_patches_more_often():
    img = torch.zeros(400, 8, 125, 125)
    img[:, 0, :25, :25] = 1.0                                     # 25 occupied patches per jet
    m = energy_mask(img, 0.6, 0.1, torch.Generator().manual_seed(0)).reshape(400, 25, 25)
    assert abs(m[:, :5, :5].float().mean().item() - 0.6) < 0.03
    assert abs(m[:, 5:, 5:].float().mean().item() - 0.1) < 0.01


def test_preprocess_range_and_layout():
    x = torch.randint(0, 256, (2, 125, 125, 8), dtype=torch.uint8)
    p = preprocess(x)
    assert p.shape == (2, 8, 125, 125) and p.min() >= 0 and p.max() <= 1.0 + 1e-6
    assert torch.allclose(p[1, 3, 10, 20], torch.log1p(x[1, 10, 20, 3].float()) / np.log(256))


def test_augment_only_flips():
    torch.manual_seed(0)
    x = torch.rand(64, 8, 125, 125)
    y = augment(x)
    assert torch.allclose(x.sum((1, 2, 3)), y.sum((1, 2, 3)), rtol=1e-5)
    for i in range(64):
        assert any(torch.equal(y[i], c) for c in (x[i], x[i].flip(1), x[i].flip(2), x[i].flip((1, 2))))


def test_uint8_cache_refuses_lossy_values():
    assert _to_uint8(np.array([0.0, 7.0, 255.0])).dtype == np.uint8
    with pytest.raises(ValueError):
        _to_uint8(np.array([0.5]))
    with pytest.raises(ValueError):
        _to_uint8(np.array([256.0]))


def test_splits_are_disjoint_stratified_and_keep_duplicates_together():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    groups = np.array([i.to_bytes(16, "little") for i in range(1000)], dtype="S16")
    groups[10] = groups[500]                                      # a duplicated jet
    y[10] = y[500]
    s = make_splits(y, groups)
    parts = [set(s[k]) for k in ("train", "val", "test")]
    assert sum(map(len, parts)) == 1000 and not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert abs(y[s["test"]].mean() - y.mean()) < 0.02
    assert any({10, 500} <= p for p in parts)
    assert set(s["train_10"]) <= set(s["train_25"]) <= set(s["train"])


def test_mass_metrics():
    true = np.array([100.0, 200.0, 300.0, 400.0])
    m = mass_metrics(true * 1.1, true)
    assert m["mae_gev"] == pytest.approx(25.0) and m["bias"] == pytest.approx(0.1)
    assert m["resolution"] == pytest.approx(0.0, abs=1e-12)


def test_recalibrate_bn_gives_exact_batch_statistics():
    torch.manual_seed(0)
    m = JetModel(Backbone("l2vit", dim=32, depth=2, heads=2, drop_path=0.0))
    xs = [torch.rand(3, 8, 125, 125) for _ in range(4)]
    m.train()
    a = m(torch.cat(xs))                      # one batch of 12: batch statistics
    recalibrate_bn(m, [torch.cat(xs)])
    m.eval()
    b = m(torch.cat(xs))                      # running statistics = that batch's
    assert torch.allclose(a[0], b[0], atol=1e-3) and torch.allclose(a[1], b[1], atol=1e-3)


def test_bootstrap_metrics_match_sklearn_on_weighted_resamples():
    from sklearn.metrics import roc_auc_score
    from stats import Boot
    rng = np.random.default_rng(0)
    y, m = rng.integers(0, 2, 300), rng.uniform(50, 300, 300)
    s = np.round(rng.random(300), 2)                              # many ties, as with fp16 logits
    b = Boot(y, m, n=5)
    for r in range(5):
        idx = np.repeat(np.arange(300), b.C[r].astype(int))       # the resample that row r encodes
        assert b.auc(s)[r] == pytest.approx(roc_auc_score(y[idx], s[idx]), abs=1e-6)
        assert b.mae(m * 1.1)[r] == pytest.approx(np.mean(np.abs(m[idx] * 0.1)), rel=1e-5)
        assert b.acc(s)[r] == pytest.approx(np.mean((s[idx] > 0.5) == y[idx]), abs=1e-6)


def test_delong_difference_matches_auc_difference():
    from sklearn.metrics import roc_auc_score
    from stats import delong
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s1, s2 = y + rng.normal(0, 1, 400), y + rng.normal(0, 1.5, 400)
    d, se, p = delong(y, s1, s2)
    assert d == pytest.approx(roc_auc_score(y, s1) - roc_auc_score(y, s2))
    assert 0 < se < 0.1 and 0 <= p <= 1
    assert delong(y, s1, s1)[2] == 1.0


def test_predict_rejects_inputs_unlike_the_training_data():
    from predict import check_input
    good = np.zeros((4, 125, 125, 8), dtype=np.float32)
    good[0, 60, 60, 1] = 37.0
    check_input(good)
    with pytest.raises(ValueError, match="shape"):
        check_input(np.zeros((4, 8, 125, 125), dtype=np.float32))    # channels first
    with pytest.raises(ValueError, match="negative"):
        check_input(good - 1)
    bad = good.copy(); bad[1, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        check_input(bad)
    with pytest.warns(UserWarning, match="normalised"):
        check_input(good / 255)                                       # already scaled to [0, 1]
