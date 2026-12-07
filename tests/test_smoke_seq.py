"""학습형 흡연 판정기(H6) 입력·정답 만들기 테스트 (numpy만 쓰므로 GPU·torch 없이 돈다)."""

import numpy as np

from msevents.smoke_seq import (
    N_FEATURES,
    attach_scores,
    frame_labels,
    joint_features,
    track_features,
    windows,
)


def _kpts(n: int) -> np.ndarray:
    """코 (100,80), 어깨 (90,100)/(110,100), 엉덩이 (90,200)/(110,200), 왼손목 (100,110)인 사람 n프레임."""
    k = np.zeros((n, 17, 3))
    k[:, 0] = [100, 80, 0.9]
    k[:, 5], k[:, 6] = [90, 100, 0.9], [110, 100, 0.9]
    k[:, 11], k[:, 12] = [90, 200, 0.9], [110, 200, 0.9]
    k[:, 9] = [100, 110, 0.9]
    return k


def _ann(events, heads):
    """흡연 구간과 프레임별 머리 점(Center head)만 있는 가짜 라벨."""
    return {"smoking": [{"start": s, "end": e} for s, e in events],
            "keypoints": {"joints": ["Center head", "Neck base"], "frames": list(heads),
                          "points": [[list(p), None] for p in heads.values()]}}


def test_joint_features_center_and_scale_by_box_and_zero_low_confidence():
    k = _kpts(1)
    k[0, 1] = [50, 50, 0.1]  # 신뢰도 낮은 관절
    f = joint_features(k, np.array([[50, 50, 150, 250]]))  # 중심 (100,150), 높이 200
    assert f.shape == (1, 51)
    assert np.allclose(f[0, 0:2], [0.0, (80 - 150) / 200])  # 코
    assert np.allclose(f[0, 2:4], 0.0)  # 신뢰도 0.1 관절의 좌표는 0
    assert np.isclose(f[0, 34 + 1], 0.1)  # 신뢰도 값은 그대로 남긴다


def test_track_features_place_rows_on_clip_timeline():
    frames = np.array([2, 3, 7])
    boxes = np.tile([50, 50, 150, 250], (3, 1)).astype(float)
    x = track_features(_kpts(3), boxes, frames, n_frames=10, image_height=1000)
    assert x.shape == (10, N_FEATURES)
    assert np.allclose(x[[0, 1, 4, 5, 6, 8, 9]], 0.0)  # 안 보이는 프레임은 모두 0
    assert np.allclose(x[frames, 53], 1.0)  # 보임
    assert np.allclose(x[frames, 52], 1.0) and np.allclose(x[frames, 51], 0.3)  # 손-입 0.3 (30px / 몸통 100px)
    assert np.allclose(x[frames, 54], 0.2)  # 박스 높이 200 / 영상 높이 1000


def test_frame_labels_follow_evaluation_definition():
    box = [0, 0, 100, 200]
    frames = np.arange(30)
    boxes = np.tile(box, (30, 1)).astype(float)
    inside, outside = np.array([50.0, 20.0]), np.array([500.0, 20.0])
    heads = {f: inside for f in range(20, 25)}  # 20~24: 이 트랙이 흡연자
    heads[26] = outside  # 26: 다른 사람이 흡연자
    y = frame_labels(frames, boxes, _ann([(20, 28)], heads), "smoking", n_frames=32, tol=6)
    assert (y[:14] == 0).all()  # 시작 6프레임 전보다 앞: 음성
    assert (y[14:20] == -1).all()  # 시작 직전: 학습에 안 씀
    assert (y[20:25] == 1).all()
    assert y[25] == 1  # 머리 라벨이 없지만 구간 안에서 대부분 흡연자였던 트랙
    assert y[26] == 0  # 그 프레임의 흡연자는 다른 사람
    assert (y[29:] == -1).all()  # 끝난 뒤, 트랙이 안 보이는 프레임(30, 31)


def test_frame_labels_mobility_clip_is_all_negative_where_visible():
    y = frame_labels(np.array([1, 2]), np.zeros((2, 4)), {}, "mobility", n_frames=4)
    assert y.tolist() == [-1, 0, 0, -1]


def test_windows_end_at_each_frame_and_pad_before_clip_start():
    x = np.arange(5, dtype=float)[:, None] + 1  # 값 1..5
    w = windows(x, np.array([0, 4]), length=3)
    assert w.shape == (2, 3, 1)
    assert w[0, :, 0].tolist() == [0, 0, 1]
    assert w[1, :, 0].tolist() == [3, 4, 5]


def test_attach_scores_maps_track_frames_and_reports_coverage():
    preds = [{"clip_id": "C_a", "tracks": {"3": {"frames": [5, 6, 7]}}},
             {"clip_id": "C_b", "tracks": {"3": {"frames": [1]}}}]
    clip_id, track = np.array(["C_a", "C_b"]), np.array([3, 3])
    cov = attach_scores(preds, clip_id, track, track_index=np.array([0, 0, 1]), frame=np.array([5, 6, 1]),
                        score=np.array([0.1, 0.9, 0.5]))
    assert preds[0]["tracks"]["3"]["smoke_score"] == [0.1, 0.9, None]
    assert preds[1]["tracks"]["3"]["smoke_score"] == [0.5]
    assert np.isclose(cov, 3 / 4)


def test_attach_scores_merges_parts_of_relinked_track():
    # 재연결로 트랙 2(프레임 0~1)와 트랙 7(프레임 4~5)이 트랙 2 하나가 된 경우
    preds = [{"clip_id": "C_a", "tracks": {"2": {"frames": [0, 1, 4, 5], "parts": [2, 7]}}}]
    clip_id, track = np.array(["C_a", "C_a"]), np.array([2, 7])
    cov = attach_scores(preds, clip_id, track, track_index=np.array([0, 0, 1, 1]), frame=np.array([0, 1, 4, 5]),
                        score=np.array([0.1, 0.2, 0.8, 0.9]))
    assert preds[0]["tracks"]["2"]["smoke_score"] == [0.1, 0.2, 0.8, 0.9]
    assert np.isclose(cov, 1.0)
