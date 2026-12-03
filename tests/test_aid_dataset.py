"""보조기구 학습 데이터 함수 테스트."""

import numpy as np

from msevents.data.aid_dataset import (
    boxes_by_frame,
    contains,
    is_free,
    ncc,
    paste,
    patch_region,
    to_yolo_lines,
)


def test_boxes_by_frame_groups_tracks():
    tracks = [{"label": "cane", "frames": [1, 2], "boxes": [[0, 0, 10, 10], [1, 1, 11, 11]]},
              {"frames": [2], "boxes": [[5, 5, 20, 20]]}]  # people 트랙처럼 label이 없는 경우
    out = boxes_by_frame(tracks)
    assert out[1] == [("cane", (0.0, 0.0, 10.0, 10.0))]
    assert [label for label, _ in out[2]] == ["cane", "person"]


def test_yolo_lines_normalize_and_clip():
    lines = to_yolo_lines([(2, (-10, 0, 10, 50)), (0, (100, 100, 101, 101))], width=200, height=100)
    # 첫 박스는 x가 0~10으로 잘린다 -> 중심 5/200, 폭 10/200. 두 번째는 1px라 버린다.
    assert lines == ["2 0.025000 0.250000 0.050000 0.500000"]


def test_patch_region_includes_the_user():
    cane, user, other = (50, 40, 60, 100), (30, 0, 70, 100), (150, 0, 190, 100)
    region = patch_region(cane, [other, user], width=200, height=120, margin=5)
    assert region == (25, 0, 75, 105)  # 사용자 박스와 합치고 여백 5 (위쪽은 0에서 잘림)
    assert contains(region, cane) and contains(region, user)


def test_is_free_rejects_overlap():
    assert is_free((0, 0, 10, 10), [(20, 20, 30, 30)], margin=4)
    assert not is_free((0, 0, 10, 10), [(12, 12, 30, 30)], margin=4)  # 여백 4px 안으로 들어옴


def test_paste_copies_center_and_keeps_outside():
    dst = np.zeros((40, 40, 3), np.uint8)
    src = np.full((40, 40, 3), 200, np.uint8)
    out = paste(dst, src, (10, 10, 30, 30), feather=4)
    assert out[20, 20, 0] == 200  # 가운데는 src 그대로
    assert out[5, 5, 0] == 0 and out[35, 35, 0] == 0  # 영역 밖은 dst 그대로
    assert 0 < out[10, 20, 0] < 200  # 테두리는 섞인 값


def test_ncc_same_and_different_scene():
    rng = np.random.default_rng(0)
    a = rng.random((20, 30))
    assert ncc(a, a * 2 + 1) > 0.99  # 밝기·대비만 달라도 같은 장면
    assert abs(ncc(a, rng.random((20, 30)))) < 0.3
