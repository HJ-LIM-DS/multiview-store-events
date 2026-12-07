import numpy as np
import pytest

pytest.importorskip("cv2")  # CI는 OpenCV(ml 그룹)를 설치하지 않으므로 건너뛴다

from msevents.triton import AID_HW, POSE_HW, decode_detections, decode_pose, letterbox


def test_letterbox_full_hd_matches_ultralytics_padding():
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[:, :, 2] = 200  # BGR의 R 채널
    lb = letterbox(img, POSE_HW)
    assert lb.image.shape == (3, 384, 640)
    assert lb.ratio == pytest.approx(1 / 3)
    assert lb.pad == (0, 12)  # 1080 / 3 = 360, 위아래 12픽셀씩 채움
    assert lb.image[0, 100, 100] == 200  # RGB 순서로 바뀜
    assert lb.image[0, 0, 0] == 114  # 채운 부분
    lb = letterbox(img, AID_HW)
    assert lb.image.shape == (3, 544, 960) and lb.pad == (0, 2)


def test_decode_restores_original_coordinates_and_filters_by_score():
    lb = letterbox(np.zeros((1080, 1920, 3), dtype=np.uint8), POSE_HW)
    raw = np.zeros((300, 6), dtype=np.float32)
    raw[0] = [10, 12, 20, 112, 0.9, 1]  # 레터박스 좌표
    raw[1] = [0, 0, 5, 5, 0.04, 0]  # 기준 아래
    raw[2] = [-5, 300, 700, 400, 0.5, 2]  # 프레임 밖으로 나간 박스
    det = decode_detections(raw, lb, (1080, 1920), conf=0.05)
    assert len(det["box"]) == 2
    assert np.allclose(det["box"][0], [30, 0, 60, 300])
    assert np.allclose(det["box"][1], [0, 864, 1920, 1080])  # 잘림
    assert det["cls"].tolist() == [1, 2]


def test_decode_pose_scales_keypoints_without_clipping():
    lb = letterbox(np.zeros((1080, 1920, 3), dtype=np.uint8), POSE_HW)
    raw = np.zeros((300, 57), dtype=np.float32)
    raw[0, :6] = [10, 12, 20, 112, 0.8, 0]
    raw[0, 6:9] = [-1, 12, 0.7]  # 첫 관절: 프레임 왼쪽 밖
    out = decode_pose(raw, lb, (1080, 1920), conf=0.1)
    assert out["kpt"].shape == (1, 17, 3)
    assert np.allclose(out["kpt"][0, 0], [-3, 0, 0.7])
