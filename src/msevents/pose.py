"""사람 포즈(관절 위치) 공통 코드.

- COCO 17관절 이름, 데이터셋 관절(Kinect식 17관절)과의 대응표
- 사전학습 포즈 모델(YOLO pose) 추론 결과를 클립 단위 파일로 저장·불러오기
- 정답 관절과 비교하는 PCK 지표

PCK(Percentage of Correct Keypoints): 예측 관절이 정답에서 "기준 길이 x alpha" 안에 들어온 비율.
여기서는 기준 길이를 정답 관절들의 세로 범위(대략 사람 키)로 잡는다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from msevents.data.cvat import JOINTS

COCO_KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)

# 데이터셋 관절 이름 -> COCO 관절 번호. 위치가 거의 같은 관절만 짝짓는다.
# 손(hand)은 손목보다 조금 손끝 쪽, 발(foot)은 발목보다 조금 아래라 약간의 고정 오차가 있지만
# 여러 모델을 같은 기준으로 비교하는 데에는 문제없다. 머리 중심·골반·척추는 COCO에 짝이 없어 뺀다.
GT_TO_COCO = {
    "Left shoulder": 5, "Right shoulder": 6,
    "Left elbow": 7, "Right elbow": 8,
    "Left hand": 9, "Right hand": 10,
    "Left hip": 11, "Right hip": 12,
    "Left knee": 13, "Right knee": 14,
    "Left foot": 15, "Right foot": 16,
}
MATCHED_GT_NAMES = tuple(GT_TO_COCO)  # 비교에 쓰는 정답 관절 이름 (순서 고정)
MATCHED_COCO_IDX = np.array([GT_TO_COCO[n] for n in MATCHED_GT_NAMES])
HAND_MASK = np.array([n.endswith("hand") for n in MATCHED_GT_NAMES])  # 흡연 판정에 중요한 손 관절

# 좌우를 뒤집은 COCO 번호 (라벨의 좌우 기준이 '사람 기준'인지 '화면 기준'인지 확인할 때 쓴다)
_MIRROR = {5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}
MATCHED_COCO_IDX_MIRRORED = np.array([_MIRROR[i] for i in MATCHED_COCO_IDX])


def gt_points_to_array(points_row: list) -> np.ndarray:
    """정답 한 프레임(데이터셋 관절 순서, 없는 관절은 None)을 비교용 (12, 2) 배열로 바꾼다. 없는 관절은 NaN."""
    out = np.full((len(MATCHED_GT_NAMES), 2), np.nan, dtype=np.float32)
    for j, name in enumerate(MATCHED_GT_NAMES):
        p = points_row[JOINTS.index(name)]
        if p is not None:
            out[j] = p
    return out


def match_and_score(
    gt_xy: np.ndarray,
    pred_kpts: np.ndarray,
    coco_idx: np.ndarray = MATCHED_COCO_IDX,
    alpha: float = 0.1,
    miss_ratio: float = 0.5,
) -> np.ndarray:
    """정답 한 사람과 가장 가까운 예측 사람을 짝지은 뒤, 관절별 정답 여부(1/0, 정답이 없는 관절은 NaN)를 돌려준다.

    gt_xy: (J, 2) 정답 좌표, pred_kpts: (N, 17, 3) 예측 (x, y, 신뢰도)
    짝짓기: 관절 거리의 중앙값이 가장 작은 예측 사람. 그 값이 기준 길이 x miss_ratio 보다 크면
    근처에 예측된 사람이 없는 것(=놓침)으로 보고 모든 관절을 0으로 센다.
    """
    valid = ~np.isnan(gt_xy).any(axis=1)
    result = np.full(len(gt_xy), np.nan)
    if valid.sum() < 2:
        return result  # 관절이 1개 이하면 기준 길이(세로 범위)를 정할 수 없다
    ref = float(np.ptp(gt_xy[valid, 1]))
    if ref < 1.0:
        return result
    if len(pred_kpts) == 0:
        result[valid] = 0.0
        return result
    cand = pred_kpts[:, coco_idx, :2]  # (N, J, 2)
    dist = np.linalg.norm(cand - gt_xy[None], axis=2)  # (N, J) 예측 사람별 관절 거리
    median = np.median(dist[:, valid], axis=1)
    best = int(np.argmin(median))
    if median[best] > miss_ratio * ref:
        result[valid] = 0.0
        return result
    result[valid] = (dist[best, valid] <= alpha * ref).astype(float)
    return result


def results_to_arrays(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ultralytics 결과 한 장을 (박스 (N,4) xyxy, 점수 (N,), 관절 (N,17,3)) numpy 배열로 바꾼다."""
    boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32).reshape(-1, 4)
    scores = result.boxes.conf.cpu().numpy().astype(np.float32).reshape(-1)
    if result.keypoints is None:
        kpts = np.zeros((0, 17, 3), dtype=np.float32)
    else:
        kpts = result.keypoints.data.cpu().numpy().astype(np.float32).reshape(-1, 17, 3)
    return boxes, scores, kpts


def save_pose_cache(path: Path, per_frame: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """클립 한 개의 프레임별 결과를 한 파일(npz)로 저장한다.

    프레임마다 사람 수가 달라서, 모든 사람을 한 줄로 이어 붙이고 frame 배열에 각 줄의 프레임 번호를 적는다.
    임시 파일에 쓴 뒤 이름을 바꿔, 도중에 멈춰도 반쯤 쓰인 파일이 남지 않게 한다.
    """
    if not per_frame:
        raise ValueError(f"저장할 프레임이 없습니다: {path.name} (영상을 읽지 못했을 수 있습니다)")
    frames =np.concatenate([np.full(len(b), i, dtype=np.int32) for i, (b, _, _) in enumerate(per_frame)])
    boxes = np.concatenate([b for b, _, _ in per_frame]).astype(np.float32)
    scores = np.concatenate([s for _, s, _ in per_frame]).astype(np.float32)
    kpts = np.concatenate([k for _, _, k in per_frame]).astype(np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, frame=frames, box=boxes, score=scores, kpt=kpts, n_frames=np.int32(len(per_frame)))
    tmp.replace(path)


def load_pose_cache(path: Path) -> dict[str, np.ndarray]:
    """save_pose_cache로 저장한 파일을 읽는다. 키: frame, box, score, kpt, n_frames"""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
