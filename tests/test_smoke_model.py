"""학습형 흡연 판정기(H6) 모델 테스트. torch가 없는 CI에서는 건너뛴다."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from msevents.smoke_model import ARCHS, average_precision, gather_windows, padded, predict
from msevents.smoke_seq import N_FEATURES, windows


def test_gather_windows_matches_numpy_windows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 10, N_FEATURES)).astype(np.float32)
    xp = padded(x, window=4)
    got = gather_windows(xp, torch.tensor([1, 1, 0]), torch.tensor([0, 9, 5]), window=4).numpy()
    for row, (i, t) in zip(got, [(1, 0), (1, 9), (0, 5)]):
        assert np.allclose(row, windows(x[i], np.array([t]), length=4)[0])


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_models_score_one_value_per_window(arch):
    torch.manual_seed(0)
    model = ARCHS[arch]()
    x = np.zeros((3, 130, N_FEATURES), dtype=np.float32)
    p = predict(model, padded(x), np.array([0, 1, 2, 2]), np.array([0, 50, 129, 3]))
    assert p.shape == (4,) and ((p > 0) & (p < 1)).all()
    assert sum(q.numel() for q in model.parameters()) < 60_000  # 작은 모델


def test_average_precision():
    assert average_precision(np.array([0.9, 0.8, 0.1]), np.array([1, 0, 1])) == pytest.approx((1 + 2 / 3) / 2)
    assert np.isnan(average_precision(np.array([0.5]), np.array([0])))
