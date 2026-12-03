"""보조기구 학습 데이터 함수 테스트."""

import numpy as np
import pytest

from msevents.data.aid_dataset import (
    boxes_by_frame,
    contains,
    is_free,
    labeled_frames,
    ncc,
    paste,
    patch_region,
    poisson_paste,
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


def test_labeled_frames_unions_people_and_aids():
    ann = {"people": [{"frames": [1, 2, 3]}, {"frames": [10]}],
           "aids": [{"label": "cane", "frames": [3, 4]}]}
    assert labeled_frames(ann) == {1, 2, 3, 4, 10}


def test_poisson_paste_keeps_position_and_matches_boundary():
    pytest.importorskip("cv2")  # CI는 OpenCV(ml 그룹)를 설치하지 않으므로 건너뛴다
    yy, xx = np.mgrid[0:80, 0:100]
    dst = np.repeat((60 + 0.5 * xx + 0.3 * yy)[..., None], 3, axis=2).astype(np.uint8)  # 완만한 밝기 변화
    src = dst + 50  # 같은 장면을 더 밝은 조명에서 찍은 경우
    src[20:50, 45] = 250  # 위치 확인용 세로 선
    out = poisson_paste(dst, src, (20, 10, 70, 60))

    outside = np.ones((80, 100), bool)
    outside[10:60, 20:70] = False
    assert np.array_equal(out[outside], dst[outside])  # 영역 밖은 그대로
    diff = np.abs(out.astype(int) - dst.astype(int))[..., 0]
    assert np.argmax(diff[35]) == 45  # 선이 원래 열(45)에 그대로 붙는다 (위치 어긋남 없음)
    rest = diff[10:60, 20:70].copy()
    rest[:, 23:28] = 0  # 선 주변을 빼고 보면
    assert rest.mean() < 5  # 밝기 차이 50은 테두리를 dst에 맞추면서 거의 사라진다


def test_ncc_same_and_different_scene():
    rng = np.random.default_rng(0)
    a = rng.random((20, 30))
    assert ncc(a, a * 2 + 1) > 0.99  # 밝기·대비만 달라도 같은 장면
    assert abs(ncc(a, rng.random((20, 30)))) < 0.3
