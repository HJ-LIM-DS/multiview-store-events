"""입장·정지 규칙과 출입구 구역 테스트 (정답과 예측에 같이 쓰는 규칙이라 경계 동작을 고정해 둔다)."""

import numpy as np

from msevents.events import entry_frame, still_frames, stop_events
from msevents.zones import find_entrances, point_in_polygon

SQUARE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=float)


def boxes_at(centers, h=100.0, w=40.0):
    return np.array([[x - w / 2, y - h / 2, x + w / 2, y + h / 2] for x, y in centers])


def test_point_in_polygon():
    assert point_in_polygon((50, 50), SQUARE)
    assert not point_in_polygon((150, 50), SQUARE)
    assert not point_in_polygon((50, -1), SQUARE)


def test_stop_needs_five_seconds_of_small_motion():
    # 0~9프레임은 걷고(프레임당 50px), 10~39프레임은 제자리(흔들림 5px, 높이 100의 20% = 20px 미만)
    centers = [(i * 50, 0) for i in range(10)] + [(600 + (i % 2) * 5, 0) for i in range(30)]
    frames = np.arange(40)
    events = stop_events(frames, boxes_at(centers))
    assert len(events) == 1
    # 10번 프레임부터 멈췄으니 15프레임이 다 채워지는 24번 프레임에 처음 알림이 난다
    assert events[0] == {"frame": 24, "end": 39}


def test_stop_tolerates_short_occlusion_but_not_long():
    centers = [(0, 0)] * 30
    frames = np.arange(30)
    keep = (frames < 10) | (frames > 12)  # 3프레임 가려짐: 15프레임 중 12프레임 이상 보이므로 이어진 정지
    assert len(stop_events(frames[keep], boxes_at(centers)[keep])) == 1
    keep = (frames < 5) | (frames > 14)  # 10프레임 가려짐: 판단할 수 없는 구간이 길어 정지가 끊긴다
    assert len(still_frames(frames[keep], boxes_at(centers)[keep])) < 30 - 10


def test_moving_person_never_stops():
    centers = [(i * 5, 0) for i in range(40)]  # 15프레임 동안 70px 이동 > 20px
    assert stop_events(np.arange(40), boxes_at(centers)) == []


def test_entry_requires_late_appearance_in_zone():
    zones = [SQUARE]
    inside = boxes_at([(50, 50), (120, 50), (200, 50)])
    assert entry_frame([10, 11, 12], inside, zones) == 10
    assert entry_frame([1, 2, 3], inside, zones) is None  # 클립 시작부터 보이던 사람
    outside = boxes_at([(300, 300)] * 3)
    assert entry_frame([10, 11, 12], outside, zones) is None
    assert entry_frame([10, 11, 12], inside, []) is None  # 출입구가 안 보이는 카메라


def test_find_entrances_keeps_cluster_with_exits():
    entries = np.array([[10, 10], [20, 15], [15, 20], [500, 500]], dtype=float)
    exits = np.array([[12, 12], [600, 600]], dtype=float)
    zones, candidates = find_entrances(entries, exits, cluster_dist=50, margin=5, min_entry_share=0.25,
                                       min_exit_share=0.25)
    assert len(zones) == 1  # (500,500) 덩어리는 나간 사람이 없어 출입구가 아니다
    assert point_in_polygon((15, 15), zones[0])
    assert [c["accepted"] for c in candidates] == [True, False]
