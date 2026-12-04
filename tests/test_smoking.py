"""흡연 규칙 판정기 테스트 (가짜 관절과 가짜 신호)."""

import numpy as np

from msevents.smoking import alarm_frames, approach_frames, hand_mouth_signal


def _person(wrist_xy, hips_visible=True):
    """어깨 (90,100)/(110,100), 엉덩이 (90,200)/(110,200), 코 (100,80)인 사람. 몸통 길이 = 100."""
    k = np.zeros((17, 3))
    k[0] = [100, 80, 0.9]
    k[5], k[6] = [90, 100, 0.9], [110, 100, 0.9]
    k[11], k[12] = [90, 200, 0.9 if hips_visible else 0.0], [110, 200, 0.9 if hips_visible else 0.0]
    k[9] = [*wrist_xy, 0.9]  # 왼손목
    k[10] = [150, 250, 0.0]  # 오른손목은 안 보임
    return k


def test_signal_normalizes_by_torso_and_uses_visible_wrist():
    s = hand_mouth_signal(np.stack([_person((100, 110))]))
    assert np.isclose(s[0], 30 / 100)  # 코까지 30px / 몸통 100px


def test_signal_falls_back_to_shoulder_width_when_hips_hidden():
    s = hand_mouth_signal(np.stack([_person((100, 110), hips_visible=False)]))
    assert np.isclose(s[0], 30 / (1.5 * 20))  # 어깨 너비 20px x 1.5


def test_approaches_use_hysteresis_and_skip_nan():
    #          멀리  가까이 떨림(0.5는 far 0.6 미만이라 아직 멀어지지 않음)  안보임  멀리  가까이
    signal = np.array([0.9, 0.2, 0.5, 0.3, np.nan, 0.8, 0.1])
    assert approach_frames(signal, near=0.35, far=0.6) == [1, 6]


def test_alarm_needs_k_approaches_within_window_and_is_not_repeated():
    signal = np.full(200, 0.9)
    for t in (10, 30, 50, 70, 150):  # 접근 동작 5번
        signal[t] = 0.1
    # 10, 30 -> 30에서 2번째 접근 -> 알림. 50, 70은 직전 알림 후 window(60) 안이라 다시 알리지 않음.
    # 150: 직전 접근(70)과 80프레임 차이라 창 안에 접근이 1번뿐 -> 알림 없음.
    assert alarm_frames(signal, window=60, k=2) == [30]


def test_threshold_alarms_respects_refractory_window():
    from msevents.smoking import threshold_alarms

    score = np.full(300, 0.1)
    score[[50, 60, 200]] = 0.9
    score[100] = np.nan
    assert threshold_alarms(score, 0.5, window=120) == [50, 200]
    assert threshold_alarms(score, 0.95) == []
