"""보조기구-사람 연결과 엄격한 교통약자 게이트.

1) 연결: 프레임마다 보조기구 박스를 사람 박스 하나에 1:1로 붙인다.
   - 휠체어: 사람 박스 가운데 휠체어 박스 안에 들어간 면적 비율 >= 0.5
     휠체어에 앉은 사람은 박스 대부분이 휠체어 박스와 겹치고, 뒤에서 미는 보호자는 몸 대부분이 휠체어 밖에 있다.
     train 정답으로 확인한 결과, 이 기준에서 연결된 사람이 정답 교통약자인 비율 98.5%,
     다른 사람이 기준을 넘는 프레임 1.3% (박스 IoU를 쓰면 2.2%, 손에 드는 기구와 같은 기준을 쓰면 23%).
   - 목발·지팡이(손에 드는 기구): 보조기구 박스 가운데 사람 박스(사방 10% 넓힘) 안에 들어간 비율 >= 0.3
     train 정답에서 정답 쌍의 90% 이상이 이 기준을 넘는다.
   - 1:1 배정은 헝가리안 알고리즘으로 점수 합이 최대가 되게 한다. 보조기구 하나가 여러 사람에게 붙지 않는다.

2) 게이트: 트랙마다 "보조기구가 연결된 프레임 수"를 세고, min_aid_frames에 처음 도달한 프레임에 교통약자로 확정한다.
   확정되지 않은 트랙(일반인)의 이벤트로는 알림을 내지 않는다.
   min_aid_frames는 dev에서 "일반인 확정 0건"과 "일반인 입장·정지 알림 0건"을 함께 지키는 값 중
   가장 작은 값(재현율이 가장 높은 값)으로 정해 고정한다(docs/preregistration.md 2.2).

3) 최근 보조기구 조건(3주 차): 확정된 트랙이라도 알림 시각 ± 15프레임(5초) 안에 보조기구 연결이 없으면
   알림을 내지 않는다(aid_near). 수치는 튜닝하지 않는 고정값이다(docs/preregistration.md 7.2).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

AID_CLASSES = ("wheelchair", "crutches", "cane")  # 탐지기 클래스 번호 순서와 같다
WHEELCHAIR_MIN = 0.5
HANDHELD_MIN = 0.3
PERSON_EXPAND = 0.1


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """박스 묶음 a (N,4), b (M,4)의 교집합 넓이 표 (N, M)."""
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.clip(w, 0, None) * np.clip(h, 0, None)


def _area(b: np.ndarray) -> np.ndarray:
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def _expand(b: np.ndarray, ratio: float) -> np.ndarray:
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return np.stack([b[:, 0] - ratio * w, b[:, 1] - ratio * h, b[:, 2] + ratio * w, b[:, 3] + ratio * h], axis=1)


def link_scores(person_boxes: np.ndarray, aid_boxes: np.ndarray, aid_classes: np.ndarray) -> np.ndarray:
    """사람 (N,4)과 보조기구 (M,4) 사이의 연결 점수 (N, M). 클래스별 기준을 못 넘으면 0."""
    person_boxes = np.asarray(person_boxes, dtype=float).reshape(-1, 4)
    aid_boxes = np.asarray(aid_boxes, dtype=float).reshape(-1, 4)
    aid_classes = np.asarray(aid_classes, dtype=int).reshape(-1)
    if len(person_boxes) == 0 or len(aid_boxes) == 0:
        return np.zeros((len(person_boxes), len(aid_boxes)))
    person_in_aid = _intersection(person_boxes, aid_boxes) / np.maximum(_area(person_boxes)[:, None], 1e-9)
    aid_in_person = (_intersection(_expand(person_boxes, PERSON_EXPAND), aid_boxes)
                     / np.maximum(_area(aid_boxes)[None, :], 1e-9))
    is_wheelchair = aid_classes[None, :] == AID_CLASSES.index("wheelchair")
    score = np.where(is_wheelchair, person_in_aid, aid_in_person)
    threshold = np.where(is_wheelchair, WHEELCHAIR_MIN, HANDHELD_MIN)
    return np.where(score >= threshold, score, 0.0)


def link_aids(person_boxes: np.ndarray, aid_boxes: np.ndarray, aid_classes: np.ndarray) -> np.ndarray:
    """보조기구마다 연결된 사람 번호를 돌려준다 (M,). 연결이 없으면 -1."""
    score = link_scores(person_boxes, aid_boxes, aid_classes)
    owner = np.full(score.shape[1], -1, dtype=int)
    if score.size == 0:
        return owner
    rows, cols = linear_sum_assignment(-score)
    for r, c in zip(rows, cols):
        if score[r, c] > 0:
            owner[c] = r
    return owner


def aid_evidence(det_frames: np.ndarray, det_boxes: np.ndarray, det_track_ids: np.ndarray,
                 aid_frames: np.ndarray, aid_boxes: np.ndarray, aid_classes: np.ndarray) -> dict[int, dict]:
    """클립 전체에서 트랙별 보조기구 증거를 모은다.

    det_*: 사람 탐지(트랙 ID가 -1이면 트랙 없음), aid_*: 보조기구 탐지(점수 기준을 넘은 것만)
    반환: {트랙 ID: {"frames": 보조기구가 연결된 프레임 목록, "classes": Counter(클래스 이름)}}
    """
    out: dict[int, dict] = {}
    keep = det_track_ids >= 0
    det_frames, det_boxes, det_track_ids = det_frames[keep], det_boxes[keep], det_track_ids[keep]
    for f in np.unique(aid_frames):
        p_idx = np.flatnonzero(det_frames == f)
        a_idx = np.flatnonzero(aid_frames == f)
        if len(p_idx) == 0:
            continue
        owner = link_aids(det_boxes[p_idx], aid_boxes[a_idx], aid_classes[a_idx])
        for a, p in zip(a_idx, owner):
            if p < 0:
                continue
            tid = int(det_track_ids[p_idx[p]])
            entry = out.setdefault(tid, {"frames": [], "classes": Counter()})
            if not entry["frames"] or entry["frames"][-1] != int(f):  # 한 프레임에 기구가 둘이어도 1번만 센다
                entry["frames"].append(int(f))
            entry["classes"][AID_CLASSES[int(aid_classes[a])]] += 1
    return out


def aid_near(aid_frames: list[int], frame: int, window: int) -> bool:
    """트랙에 frame ± window 프레임 안에 보조기구가 연결된 프레임이 하나라도 있는가.

    최근 보조기구 조건(3주 차, docs/preregistration.md 7.2)에 쓴다. 게이트는 트랙 전체에서 증거를 모으므로,
    추적 ID가 휠체어 사용자에서 미는 사람으로 바뀌면 확정 상태가 미는 사람에게 넘어간다.
    알림 시각 근처에도 그 트랙에 보조기구가 붙어 있는지 확인해, 바뀐 뒤의 사람으로 알림이 나가는 것을 막는다.
    """
    lo = bisect_left(aid_frames, frame - window)
    return lo < len(aid_frames) and aid_frames[lo] <= frame + window


def confirm_frame(aid_frames: list[int], min_aid_frames: int) -> int | None:
    """보조기구가 연결된 프레임 수가 min_aid_frames에 처음 도달한 프레임. 도달하지 못하면 None.

    min_aid_frames가 0이면 게이트를 끈 것으로 보고 모든 트랙을 처음부터 확정한다(-1을 돌려준다). 비교 실험용.
    """
    frames = sorted(aid_frames)
    if min_aid_frames <= 0:
        return -1
    if len(frames) < min_aid_frames:
        return None
    return frames[min_aid_frames - 1]
