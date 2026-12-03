"""포즈 비교(PCK)와 캐시 저장 형식 테스트 (가짜 좌표 사용)."""

import numpy as np

from msevents.data.cvat import JOINTS
from msevents.pose import (
    MATCHED_COCO_IDX,
    MATCHED_COCO_IDX_MIRRORED,
    MATCHED_GT_NAMES,
    gt_points_to_array,
    load_pose_cache,
    match_and_score,
    save_pose_cache,
)


def _gt():
    """세로 범위가 100px(=기준 길이)인 정답 12관절."""
    ys = np.linspace(0, 100, len(MATCHED_GT_NAMES))
    return np.stack([np.full_like(ys, 50.0), ys], axis=1).astype(np.float32)


def _pred_from(gt, offset_xy):
    """정답 좌표에 offset을 더한 예측 사람 1명을 (1, 17, 3) 형태로 만든다."""
    kpts = np.zeros((1, 17, 3), dtype=np.float32)
    kpts[0, MATCHED_COCO_IDX, :2] = gt + offset_xy
    kpts[0, :, 2] = 0.9
    return kpts


def test_gt_points_to_array_uses_joint_names():
    row = [None] * len(JOINTS)
    row[JOINTS.index("Left hand")] = [10.0, 20.0]
    arr = gt_points_to_array(row)
    assert arr[MATCHED_GT_NAMES.index("Left hand")].tolist() == [10.0, 20.0]
    assert np.isnan(arr[MATCHED_GT_NAMES.index("Right hand")]).all()


def test_nearest_person_is_matched_and_scored():
    gt = _gt()
    near = _pred_from(gt, np.array([5.0, 0.0]))  # 5px 차이 < 10px(=0.1 x 100) -> 정답
    near[0, MATCHED_COCO_IDX[0], 0] += 20.0  # 첫 관절만 25px 차이 -> 오답
    far = _pred_from(gt, np.array([500.0, 0.0]))
    score = match_and_score(gt, np.concatenate([far, near]))
    assert score[0] == 0.0 and (score[1:] == 1.0).all()


def test_no_or_far_prediction_counts_as_miss():
    gt = _gt()
    assert (match_and_score(gt, np.zeros((0, 17, 3), np.float32)) == 0).all()
    assert (match_and_score(gt, _pred_from(gt, np.array([500.0, 0.0]))) == 0).all()


def test_missing_gt_joints_are_nan():
    gt = _gt()
    gt[0] = np.nan
    score = match_and_score(gt, _pred_from(_gt(), np.array([0.0, 0.0])))
    assert np.isnan(score[0]) and (score[1:] == 1.0).all()


def test_mirrored_index_swaps_left_and_right():
    left_hand = MATCHED_GT_NAMES.index("Left hand")
    assert MATCHED_COCO_IDX[left_hand] == 9 and MATCHED_COCO_IDX_MIRRORED[left_hand] == 10


def test_pose_cache_round_trip(tmp_path):
    two = (np.ones((2, 4), np.float32), np.array([0.9, 0.5], np.float32), np.ones((2, 17, 3), np.float32))
    zero = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 17, 3), np.float32))
    path = tmp_path / "clip.npz"
    save_pose_cache(path, [two, zero, two])
    data = load_pose_cache(path)
    assert data["frame"].tolist() == [0, 0, 2, 2]
    assert data["kpt"].shape == (4, 17, 3) and int(data["n_frames"]) == 3
    assert not list(tmp_path.glob("*.tmp.npz"))
