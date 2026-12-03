"""정답 교통약자 1명 기준의 추적 지표.

이동약자 클립에는 라벨된 사람이 교통약자 1명뿐이다(직원·보호자 같은 일반인은 라벨이 없다).
일반적인 MOT 지표는 화면의 모든 사람을 정답으로 가정하므로, 그대로 쓰면 라벨 없는 사람의 트랙이 전부 오답이 된다.
그래서 정답 1명에 대해서만 잰다.

- 탐지 재현율: 정답 박스가 있는 프레임 가운데, IoU가 기준 이상인 예측 박스(트랙 ID가 있는 것)가 있는 비율
- 트랙 조각 수: 정답 사람과 짝지어진 서로 다른 예측 트랙 ID의 수 (1이 이상적. 끊길수록 커진다)
- IDF1 (정답 1명 기준): 정답과 가장 많이 짝지어진 예측 트랙 하나를 '그 사람의 트랙'으로 보고
    IDTP = 그 트랙이 정답과 짝지어진 프레임 수
    IDFN = 정답 프레임 수 - IDTP              (놓쳤거나 다른 ID로 잡힌 프레임)
    IDFP = 그 트랙이 있지만 정답과 짝이 아닌 프레임 수 (다른 사람에게 옮겨 붙었거나 엉뚱한 곳)
    IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN)

무시 구간: 정답 트랙 중간의 짧은 라벨 공백(최대 max_gap 프레임) 동안은 예측 트랙이 있어도 IDFP로 세지 않는다.
사람이 보이는데 라벨이 빠졌거나, 진열대에 반쯤 가려 라벨러가 박스를 생략한 구간일 수 있기 때문이다.
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

import numpy as np

from msevents.bytetrack import iou_matrix


def gt_person_boxes(people: list[dict], identity: str = "1") -> dict[int, np.ndarray]:
    """라벨 JSON의 people 트랙에서 같은 identity의 조각들을 합쳐 {프레임: 박스}로 만든다."""
    out: dict[int, np.ndarray] = {}
    for track in people:
        if track.get("identity") != identity:
            continue
        for frame, box in zip(track["frames"], track["boxes"]):
            out.setdefault(int(frame), np.asarray(box, dtype=float))  # 조각이 겹치는 프레임은 먼저 나온 박스 사용
    return out


def ignore_frames(gt_frames: list[int], max_gap: int) -> set[int]:
    """정답 프레임 사이의 공백 중 길이가 max_gap 이하인 구간의 프레임 번호들."""
    out: set[int] = set()
    for a, b in pairwise(sorted(gt_frames)):  # 이웃한 정답 프레임 쌍 (a, b)
        if 1 < b - a <= max_gap + 1:
            out.update(range(a + 1, b))
    return out


def evaluate_person(
    gt: dict[int, np.ndarray],
    pred_frames: np.ndarray,
    pred_boxes: np.ndarray,
    pred_ids: np.ndarray,
    iou_threshold: float = 0.5,
    max_gap: int = 15,
) -> dict:
    """정답 1명(gt: {프레임: 박스})에 대한 탐지 재현율, 트랙 조각 수, IDF1을 계산한다.

    pred_*: 포즈 캐시 형식(탐지마다 한 줄)의 프레임 번호, 박스, 트랙 ID(-1은 트랙 없음)
    """
    keep = pred_ids >= 0
    pred_frames, pred_boxes, pred_ids = pred_frames[keep], pred_boxes[keep], pred_ids[keep]

    # 1) 정답 프레임마다 IoU가 가장 큰 예측 박스와 짝짓는다 (기준 미만이면 짝 없음)
    matched: dict[int, int] = {}  # 프레임 -> 짝지어진 예측 트랙 ID
    for frame, box in gt.items():
        idx = np.flatnonzero(pred_frames == frame)
        if len(idx) == 0:
            continue
        iou = iou_matrix(box[None], pred_boxes[idx])[0]
        if iou.max() >= iou_threshold:
            matched[frame] = int(pred_ids[idx[iou.argmax()]])

    n_gt = len(gt)
    counts = Counter(matched.values())
    result = {"gt_frames": n_gt, "recall": len(matched) / n_gt if n_gt else float("nan"),
              "fragments": len(counts), "idf1": 0.0, "idtp": 0, "idfp": 0, "idfn": n_gt}
    if not counts:
        return result

    # 2) 정답과 가장 많이 짝지어진 트랙을 '그 사람의 트랙'으로 보고 IDF1 계산
    best_id, idtp = counts.most_common(1)[0]
    skip = ignore_frames(list(gt), max_gap)
    best_frames = set(pred_frames[pred_ids == best_id].tolist())
    idfp = sum(1 for f in best_frames if matched.get(f) != best_id and f not in skip)
    idfn = n_gt - idtp
    result.update(idtp=idtp, idfp=idfp, idfn=idfn, idf1=2 * idtp / (2 * idtp + idfp + idfn))
    return result
