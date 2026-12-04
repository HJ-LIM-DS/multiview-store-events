"""보조기구-사람 연결과 게이트 테스트."""

import numpy as np

from msevents.mobility import aid_evidence, confirm_frame, link_aids

WHEELCHAIR, CRUTCHES = 0, 1


def test_wheelchair_goes_to_seated_person_not_pusher():
    wheelchair = np.array([[100, 200, 300, 400]])
    seated = [120, 150, 280, 390]  # 박스 대부분이 휠체어 안
    pusher = [260, 50, 380, 400]  # 휠체어 뒤에 선 사람: 휠체어와 겹치지만 몸 대부분은 밖
    owner = link_aids(np.array([pusher, seated]), wheelchair, np.array([WHEELCHAIR]))
    assert owner.tolist() == [1]
    # 앉은 사람이 탐지되지 않아도 보호자에게 붙지 않는다
    assert link_aids(np.array([pusher]), wheelchair, np.array([WHEELCHAIR])).tolist() == [-1]


def test_handheld_aid_links_one_to_one():
    people = np.array([[0, 0, 100, 300], [400, 0, 500, 300]], dtype=float)
    crutches = np.array([[90, 100, 110, 300], [395, 100, 410, 300]], dtype=float)
    owner = link_aids(people, crutches, np.array([CRUTCHES, CRUTCHES]))
    assert owner.tolist() == [0, 1]


def test_aid_evidence_counts_frames_per_track():
    det_frames = np.array([0, 0, 1, 2])
    det_boxes = np.array([[0, 0, 100, 300], [400, 0, 500, 300], [0, 0, 100, 300], [0, 0, 100, 300]], dtype=float)
    det_tracks = np.array([1, 2, 1, 1])
    aid_frames = np.array([0, 0, 2])  # 0번 프레임에 목발 두 개(같은 사람), 2번 프레임에 하나
    aid_boxes = np.array([[90, 100, 110, 300], [10, 100, 30, 300], [90, 100, 110, 300]], dtype=float)
    ev = aid_evidence(det_frames, det_boxes, det_tracks, aid_frames, aid_boxes, np.array([1, 1, 1]))
    assert ev[1]["frames"] == [0, 2]  # 한 프레임에 기구가 둘이어도 1번만 센다
    assert 2 not in ev


def test_confirm_frame():
    assert confirm_frame([5, 1, 9], 2) == 5
    assert confirm_frame([5], 2) is None
    assert confirm_frame([], 0) == -1  # 게이트를 끈 비교 실험


def test_aid_near_checks_window_around_alarm():
    from msevents.mobility import aid_near

    frames = [10, 11, 40]
    assert aid_near(frames, 25, 15) and aid_near(frames, 55, 15)
    assert not aid_near(frames, 26 + 30, 15)  # 56: 40 + 15 = 55 밖
    assert not aid_near([], 5, 15)


def test_recent_aid_window_blocks_alarm_after_id_switch():
    """확정된 트랙이라도 알림 시각 근처에 보조기구가 없으면(추적 ID가 미는 사람으로 바뀐 경우) 알리지 않는다."""
    from msevents.pipeline import make_alarms

    track = {"frames": list(range(100)), "boxes": [[0, 0, 10, 20]] * 100, "hand_mouth": [None] * 100,
             "aid_frames": list(range(12)),  # 0~11프레임에만 휠체어가 붙음 (그 뒤 ID가 바뀜)
             "stops": [{"frame": 5, "end": 25}, {"frame": 60, "end": 80}], "entry": None}
    clip = {"n_frames": 100, "tracks": {1: track}}
    base = {"min_aid_frames": 9}
    assert [a["frame"] for a in make_alarms(clip, base)] == [5, 60]
    assert [a["frame"] for a in make_alarms(clip, {**base, "recent_aid_window": 15})] == [5]
