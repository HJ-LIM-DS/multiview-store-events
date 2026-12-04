"""H1 구조 비교의 가중치 대응표(층 번호, Detect 갈래 번호 바꾸기)와 StripPool 테스트."""

import numpy as np
import pytest

from msevents.aid_models import expand_layer_map, remap_key, transfer_state


def test_expand_layer_map():
    assert expand_layer_map([[0, 2, 0], [5, 6, 3]]) == {0: 0, 1: 1, 2: 2, 5: 3, 6: 4}


def test_remap_key_shifts_layer_and_detect_branch():
    layers = expand_layer_map([[0, 16, 0], [23, 28, 17], [33, 33, 23]])
    branches = {1: 0, 2: 1, 3: 2}
    assert remap_key("model.4.cv1.conv.weight", layers, 33, branches) == "model.4.cv1.conv.weight"
    assert remap_key("model.25.m.0.cv1.bn.bias", layers, 33, branches) == "model.19.m.0.cv1.bn.bias"
    # P2 추가로 Detect 갈래 1번(P3)이 원래 갈래 0번에 대응
    assert remap_key("model.33.cv3.1.0.0.conv.weight", layers, 33, branches) == "model.23.cv3.0.0.0.conv.weight"
    assert remap_key("model.33.one2one_cv2.3.2.bias", layers, 33, branches) == "model.23.one2one_cv2.2.2.bias"
    assert remap_key("model.33.cv2.0.0.conv.weight", layers, 33, branches) is None  # 새 P2 갈래
    assert remap_key("model.20.conv.weight", layers, 33, branches) is None  # 새 층
    assert remap_key("model.33.dfl.conv.weight", layers, 33, branches) == "model.23.dfl.conv.weight"


def test_transfer_state_skips_shape_mismatch():
    new = {"model.0.w": np.zeros((2, 2)), "model.2.w": np.zeros((3,)), "model.3.w": np.zeros((4,)),
           "model.9.w": np.zeros((1,))}
    old = {"model.0.w": np.ones((2, 2)), "model.1.w": np.ones((5,)), "model.2.w": np.ones((4,))}
    merged, stats = transfer_state(new, old, {0: 0, 2: 1, 3: 2})
    # 0 <- 0 (같은 모양), 2 <- 1 (모양 다름: 그대로 둠), 3 <- 2 (같은 모양), 9 (대응 없음)
    assert merged["model.0.w"].sum() == 4 and merged["model.2.w"].sum() == 0 and merged["model.3.w"].sum() == 4
    assert stats == {"total": 4, "transferred": 2, "no_source": 1, "shape_mismatch": 1}


def test_strip_pool_starts_as_identity_and_keeps_shape():
    torch = pytest.importorskip("torch")  # CI(GPU 의존성 없음)에서는 건너뛴다
    from msevents.aid_models import StripPool

    block = StripPool(32).eval()
    x = torch.randn(2, 32, 12, 20)
    assert torch.allclose(block(x), x)  # gamma=0이라 처음에는 입력 그대로
    with torch.no_grad():
        block.gamma.fill_(1.0)
    assert block(x).shape == x.shape and not torch.allclose(block(x), x)
