"""흡연 규칙 판정기: "손을 입에 가져가는 동작"이 짧은 시간 안에 여러 번 반복되면 흡연 후보로 본다.

데이터 분석 근거: 흡연 이벤트 안에서도 손이 머리 근처인 프레임은 42%뿐이고, 손을 입에 가져가는 동작은
이벤트당 약 4회다. 그래서 한 프레임만 보고 판단하지 않고, 시간축에서 접근 횟수를 센다.

1) 신호: 프레임마다 (왼손목-코, 오른손목-코 거리 중 작은 값) / 몸통 길이(어깨 중심 ~ 엉덩이 중심)
   사람이 카메라에서 멀거나 가까워도 같은 기준이 되도록 몸 크기로 나눈다.
2) 접근 횟수: 신호가 near 아래로 내려가면 '입 근처'에 들어간 것, far 위로 올라가야 다시 '멀어진' 것으로 본다.
   기준을 두 개(히스테리시스)로 두어, 경계에서 값이 떨려도 한 번의 동작을 여러 번으로 세지 않는다.
3) 판정: 최근 window 프레임 안에 접근이 k번 이상이면 그 프레임에 흡연 후보 알림을 낸다.
"""

from __future__ import annotations

import numpy as np

# COCO 관절 번호
NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP = 0, 5, 6, 9, 10, 11, 12


def hand_mouth_signal(kpts: np.ndarray, min_conf: float = 0.3) -> np.ndarray:
    """관절 (N, 17, 3) [x, y, 신뢰도] -> 사람마다 정규화한 손목-코 최소 거리 (N,). 계산할 수 없으면 NaN.

    몸통 길이는 어깨 중심과 엉덩이 중심 사이 거리다. 엉덩이가 가려졌으면(진열대·계산대)
    어깨 너비의 1.5배로 대신한다(성인 평균 비율에 가까운 근사).
    """
    kpts = np.asarray(kpts, dtype=float).reshape(-1, 17, 3)
    xy, ok = kpts[..., :2], kpts[..., 2] >= min_conf

    def dist(a: int, b: int) -> np.ndarray:
        d = np.linalg.norm(xy[:, a] - xy[:, b], axis=1)
        return np.where(ok[:, a] & ok[:, b], d, np.nan)

    hand = np.fmin(dist(L_WRIST, NOSE), dist(R_WRIST, NOSE))  # fmin: 한쪽이 NaN이면 다른 쪽 값
    shoulder_mid = (xy[:, L_SHOULDER] + xy[:, R_SHOULDER]) / 2
    hip_mid = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    torso = np.where(ok[:, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]].all(axis=1),
                     np.linalg.norm(shoulder_mid - hip_mid, axis=1), np.nan)
    torso = np.where(np.isnan(torso), 1.5 * dist(L_SHOULDER, R_SHOULDER), torso)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(torso > 1.0, hand / torso, np.nan)


def approach_frames(signal: np.ndarray, near: float, far: float) -> list[int]:
    """신호(프레임 순서, NaN은 관측 없음)에서 '멀리 -> 입 근처'로 들어간 프레임 번호들을 돌려준다.

    NaN 프레임은 상태를 바꾸지 않는다(가려져 안 보이는 동안의 동작은 알 수 없다).
    """
    events, is_near = [], False
    for t, value in enumerate(signal):
        if np.isnan(value):
            continue
        if not is_near and value < near:
            events.append(t)
            is_near = True
        elif is_near and value > far:
            is_near = False
    return events


def alarm_frames(signal: np.ndarray, near: float = 0.35, far: float = 0.6, window: int = 60, k: int = 2) -> list[int]:
    """최근 window 프레임 안의 접근 횟수가 k에 처음 도달한 프레임마다 알림을 낸다.

    한 번 알림을 낸 뒤에는 window 동안 다시 알리지 않는다(같은 흡연 장면의 중복 알림 방지).
    기본값은 출발점일 뿐이며 dev에서 정한다. (3 FPS에서 window 60 = 20초)
    """
    approaches = approach_frames(signal, near, far)
    alarms: list[int] = []
    for i, t in enumerate(approaches):
        recent = [a for a in approaches[: i + 1] if t - a < window]
        if len(recent) >= k and (not alarms or t - alarms[-1] >= window):
            alarms.append(t)
    return alarms


def threshold_alarms(score: np.ndarray, threshold: float, window: int = 120) -> list[int]:
    """점수(프레임 순서, NaN은 관측 없음)가 기준값 이상인 프레임에 알림을 낸다. 학습형 판정기(H6)용.

    한 번 알림을 낸 뒤 window 동안은 다시 알리지 않는다(alarm_frames와 같은 중복 방지).
    """
    alarms: list[int] = []
    for t in np.flatnonzero(np.nan_to_num(score, nan=-np.inf) >= threshold):
        if not alarms or t - alarms[-1] >= window:
            alarms.append(int(t))
    return alarms
