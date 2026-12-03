"""교통약자 이벤트 규칙: 입장과 정지 체류(5초).

같은 규칙을 정답 박스(정답 이벤트 만들기)와 예측 트랙(알림 내기)에 똑같이 적용한다.
그래서 규칙의 수치(5초, 박스 높이 20%)는 튜닝하지 않고 고정한다. 튜닝하면 정답의 정의가 바뀌기 때문이다.

정지 체류
- 어떤 프레임 t에서 최근 15프레임(5초, [t-14, t]) 동안의 박스 중심들이 지름(가장 먼 두 점 사이 거리)
  "박스 높이 중앙값 x 20%" 안에 모여 있으면 t에서 '정지 중'이다.
- 가림 때문에 박스가 빠진 프레임이 있을 수 있어, 15프레임 중 12프레임 이상 보이고 t에서 보일 때만 판단한다.
- '정지 중'인 프레임이 이어진 구간 하나가 정지 이벤트 하나다. 알림은 구간이 시작될 때 한 번 낸다.
  (사람이 움직였다가 다시 5초 멈춰야 다음 알림이 나간다)

입장
- 클립 시작 직후(2프레임 이내)부터 보이던 사람은 이미 매장 안에 있던 것으로 보고 입장으로 세지 않는다.
- 그 뒤에 처음 나타난 사람의 처음 3번의 박스 중 하나라도 중심이 출입구 구역 안이면, 처음 나타난 프레임을 입장 시각으로 본다.
"""

from __future__ import annotations

import numpy as np

from msevents.zones import box_center, in_any_zone

FPS = 3
STOP_WINDOW = 15  # 5초
STOP_MOVE_RATIO = 0.2  # 박스 높이 대비 허용 이동량
STOP_MIN_OBS = 12  # 15프레임 중 최소로 보여야 하는 프레임 수
ENTRY_START_MARGIN = 2  # 이 프레임 이하에서 이미 보이면 입장이 아니다
ENTRY_FIRST_K = 3  # 처음 몇 번의 박스까지 출입구 구역 안인지 볼지
MATCH_TOL = 6  # 예측과 정답 이벤트 시각 차이 허용 범위 (±2초)


def _sorted(frames, boxes) -> tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(frames, dtype=int).reshape(-1)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(frames, kind="stable")
    return frames[order], boxes[order]


def still_frames(frames, boxes, window: int = STOP_WINDOW, ratio: float = STOP_MOVE_RATIO,
                 min_obs: int = STOP_MIN_OBS) -> list[int]:
    """한 사람의 (프레임, 박스) 기록에서 '정지 중'인 프레임 번호들을 돌려준다."""
    frames, boxes = _sorted(frames, boxes)
    if len(frames) == 0:
        return []
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    heights = boxes[:, 3] - boxes[:, 1]
    out = []
    for t in frames:
        in_window = (frames > t - window) & (frames <= t)
        if in_window.sum() < min_obs:
            continue
        c = centers[in_window]
        diameter = np.linalg.norm(c[:, None] - c[None], axis=2).max()  # 가장 먼 두 중심 사이 거리
        if diameter < ratio * np.median(heights[in_window]):
            out.append(int(t))
    return out


def stop_events(frames, boxes, window: int = STOP_WINDOW, ratio: float = STOP_MOVE_RATIO,
                min_obs: int = STOP_MIN_OBS) -> list[dict]:
    """정지 체류 이벤트 목록 [{"frame": 알림 프레임(구간 시작), "end": 구간 끝 프레임}].

    '정지 중' 프레임 사이가 (window - min_obs + 1) 프레임 이하로 떨어져 있으면 같은 구간으로 본다.
    판단할 수 없는 프레임(가려져 박스가 빠진 프레임)이 그만큼 끼어 있어도 정지가 이어진 것으로 보기 위해서다.
    """
    still = still_frames(frames, boxes, window, ratio, min_obs)
    max_step = window - min_obs + 1
    events: list[dict] = []
    for t in still:
        if events and t - events[-1]["end"] <= max_step:
            events[-1]["end"] = t
        else:
            events.append({"frame": t, "end": t})
    return events


def entry_frame(frames, boxes, zones: list[np.ndarray], first_k: int = ENTRY_FIRST_K,
                start_margin: int = ENTRY_START_MARGIN) -> int | None:
    """입장 시각(처음 나타난 프레임)을 돌려준다. 입장이 아니면 None."""
    if not zones:
        return None
    frames, boxes = _sorted(frames, boxes)
    if len(frames) == 0 or frames[0] <= start_margin:
        return None
    if any(in_any_zone(box_center(b), zones) for b in boxes[:first_k]):
        return int(frames[0])
    return None
