"""ByteTrack 방식의 다중 객체 추적: 한 카메라 영상 안에서 프레임마다 나온 사람 박스를 같은 사람끼리 이어 붙인다.

핵심 아이디어 (Zhang et al., "ByteTrack", ECCV 2022)
1) 점수가 높은 탐지 박스로 먼저 기존 트랙과 짝짓는다.
2) 짝을 못 찾은 트랙은 점수가 낮은 박스와 한 번 더 짝짓는다.
   가려져서 점수가 떨어진 진짜 사람을 버리지 않고 살리는 단계다. 낮은 점수 박스로는 새 트랙을 만들지 않는다.
3) 그래도 남은 높은 점수 박스로 새 트랙을 시작한다.
   짝을 못 찾은 트랙은 바로 지우지 않고 max_lost 프레임 동안 '잃어버림' 상태로 기다린다(진열대 뒤 가림 대비).

짝짓기 비용은 "칼만 필터로 예측한 이번 프레임 박스"와 "탐지 박스"의 IoU다.
3 FPS에서는 프레임 사이 이동이 커서, 직전 위치 대신 속도까지 반영한 예측 위치로 비교하는 것이 중요하다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """박스 묶음 a (N,4)와 b (M,4) [x1,y1,x2,y2] 사이의 IoU 표 (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    """[x1,y1,x2,y2] -> [중심x, 중심y, 가로/세로 비, 높이]. 칼만 필터는 이 형태로 상태를 다룬다."""
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w / max(h, 1e-6), h], dtype=float)


def xyah_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, a, h = state[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBoxFilter:
    """상태 [cx, cy, a, h, vcx, vcy, va, vh]를 등속 운동 모델로 예측하고 관측으로 보정하는 칼만 필터.

    잡음 크기를 박스 높이에 비례하게 잡는다(가까워서 큰 사람은 픽셀 단위로 더 많이 움직이므로).
    std_pos, std_vel은 SORT/ByteTrack의 기본값이다. 3 FPS에 맞는 값은 dev에서 확인한다.
    """

    def __init__(self, std_pos: float = 1 / 20, std_vel: float = 1 / 160):
        self.std_pos, self.std_vel = std_pos, std_vel
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)  # 다음 위치 = 현재 위치 + 속도 x 1프레임
        self.H = np.eye(4, 8)  # 관측은 위치 4개만 보인다

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = z[3]
        mean = np.concatenate([z, np.zeros(4)])
        std = [2 * self.std_pos * h, 2 * self.std_pos * h, 1e-2, 2 * self.std_pos * h,
               10 * self.std_vel * h, 10 * self.std_vel * h, 1e-5, 10 * self.std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [self.std_pos * h, self.std_pos * h, 1e-2, self.std_pos * h,
               self.std_vel * h, self.std_vel * h, 1e-5, self.std_vel * h]
        return self.F @ mean, self.F @ cov @ self.F.T + np.diag(np.square(std))

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        R = np.diag(np.square([self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h]))  # 관측 잡음
        S = self.H @ cov @ self.H.T + R
        K = cov @ self.H.T @ np.linalg.inv(S)  # 칼만 이득: 예측과 관측을 얼마나 믿을지의 비율
        mean = mean + K @ (z - self.H @ mean)
        cov = (np.eye(8) - K @ self.H) @ cov
        return mean, cov


@dataclass
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    score: float
    hits: int = 1  # 탐지와 짝지어진 횟수
    lost: int = 0  # 연속으로 짝을 못 찾은 프레임 수 (0이면 이번 프레임에 보임)

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)


def _associate(tracks: list[Track], boxes: np.ndarray, min_iou: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """IoU 기반 헝가리안 매칭. (짝 목록, 짝 없는 트랙 번호, 짝 없는 박스 번호)를 돌려준다."""
    if not tracks or len(boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(boxes)))
    iou = iou_matrix(np.stack([t.box for t in tracks]), boxes)
    rows, cols = linear_sum_assignment(-iou)  # IoU 합이 최대가 되는 1:1 배정
    pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]
    matched_t, matched_b = {r for r, _ in pairs}, {c for _, c in pairs}
    return (pairs, [i for i in range(len(tracks)) if i not in matched_t],
            [j for j in range(len(boxes)) if j not in matched_b])


class ByteTracker:
    """프레임마다 update(boxes, scores)를 부르면 각 탐지 박스의 트랙 ID(-1은 트랙 없음)를 돌려준다.

    high: 1차 매칭과 새 트랙 후보에 쓰는 점수 기준, low: 이보다 낮은 박스는 버린다
    new_track: 이 점수 이상인 박스만 새 트랙을 시작한다
    match_iou / low_match_iou: 1차 / 2차 매칭에서 짝으로 인정하는 최소 IoU
    max_lost: 잃어버린 트랙을 기다려 주는 최대 프레임 수 (3 FPS에서 10프레임 = 약 3.3초)
    """

    def __init__(self, high: float = 0.5, low: float = 0.1, new_track: float = 0.6, match_iou: float = 0.2,
                 low_match_iou: float = 0.5, max_lost: int = 10, kalman: KalmanBoxFilter | None = None):
        self.high, self.low, self.new_track = high, low, new_track
        self.match_iou, self.low_match_iou, self.max_lost = match_iou, low_match_iou, max_lost
        self.kf = kalman or KalmanBoxFilter()
        self.tracks: list[Track] = []
        self.next_id = 1

    def _match(self, track: Track, box: np.ndarray, score: float) -> None:
        track.mean, track.cov = self.kf.update(track.mean, track.cov, xyxy_to_xyah(box))
        track.score, track.hits, track.lost = score, track.hits + 1, 0

    def update(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        ids = np.full(len(boxes), -1, dtype=int)
        for t in self.tracks:  # 모든 트랙을 이번 프레임 위치로 예측
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)

        high_idx = np.flatnonzero(scores >= self.high)
        low_idx = np.flatnonzero((scores >= self.low) & (scores < self.high))

        # 1차: 모든 트랙(보이는 중 + 잃어버림) vs 높은 점수 박스
        pairs, left_tracks, left_high = _associate(self.tracks, boxes[high_idx], self.match_iou)
        for ti, bj in pairs:
            self._match(self.tracks[ti], boxes[high_idx[bj]], scores[high_idx[bj]])
            ids[high_idx[bj]] = self.tracks[ti].track_id

        # 2차: 직전 프레임까지 보이던 트랙 중 남은 것 vs 낮은 점수 박스
        visible = [self.tracks[i] for i in left_tracks if self.tracks[i].lost == 0]
        pairs2, _, _ = _associate(visible, boxes[low_idx], self.low_match_iou)
        for ti, bj in pairs2:
            self._match(visible[ti], boxes[low_idx[bj]], scores[low_idx[bj]])
            ids[low_idx[bj]] = visible[ti].track_id

        # 짝을 못 찾은 트랙: 잃어버림 카운트를 올리고, 오래됐거나 한 번만 보인 트랙(잡음일 가능성)은 지운다
        matched_ids = set(ids[ids >= 0].tolist())
        survivors = []
        for t in self.tracks:
            if t.track_id not in matched_ids:
                t.lost += 1
                if t.lost > self.max_lost or t.hits < 2:
                    continue
            survivors.append(t)
        self.tracks = survivors

        # 남은 높은 점수 박스로 새 트랙 시작
        for bj in left_high:
            j = high_idx[bj]
            if scores[j] >= self.new_track:
                mean, cov = self.kf.initiate(xyxy_to_xyah(boxes[j]))
                self.tracks.append(Track(self.next_id, mean, cov, float(scores[j])))
                ids[j] = self.next_id
                self.next_id += 1
        return ids


def track_clip(frames: np.ndarray, boxes: np.ndarray, scores: np.ndarray, n_frames: int,
               **tracker_kwargs) -> np.ndarray:
    """포즈 캐시 형식(모든 탐지를 한 줄로 이어 붙이고 frame에 프레임 번호)을 받아 탐지별 트랙 ID를 돌려준다."""
    tracker = ByteTracker(**tracker_kwargs)
    ids = np.full(len(frames), -1, dtype=int)
    for f in range(n_frames):
        idx = np.flatnonzero(frames == f)
        ids[idx] = tracker.update(boxes[idx], scores[idx])
    return ids
