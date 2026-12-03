"""ByteTrack 추적기 테스트 (가짜 박스로 상황을 만들어 확인)."""

import numpy as np

from msevents.bytetrack import ByteTracker, iou_matrix, track_clip

EMPTY_BOXES, EMPTY_SCORES = np.zeros((0, 4)), np.zeros(0)


def box(cx, cy, w=40, h=100):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_two_people_keep_their_ids():
    tracker = ByteTracker()
    first = None
    for f in range(10):
        ids = tracker.update([box(100 + 15 * f, 200), box(100 + 15 * f, 500)], [0.9, 0.9])
        first = ids.copy() if first is None else first
        assert (ids == first).all() and len(set(ids)) == 2


def test_occluded_person_keeps_id_after_short_gap():
    tracker = ByteTracker(max_lost=10)
    for f in range(5):
        ids = tracker.update([box(100 + 10 * f, 200)], [0.9])
    person = ids[0]
    for _ in range(3):  # 진열대 뒤에 3프레임(1초) 가려짐
        tracker.update(EMPTY_BOXES, EMPTY_SCORES)
    ids = tracker.update([box(180, 200)], [0.9])  # 계속 걸어서 예측 위치 근처에 다시 나타남
    assert ids[0] == person


def test_low_score_box_extends_track_but_never_starts_one():
    tracker = ByteTracker()
    for _ in range(3):
        ids = tracker.update([box(100, 200)], [0.9])
    person = ids[0]
    # 같은 사람이 가려져 점수가 0.3으로 떨어짐 + 먼 곳의 낮은 점수 잡음 박스
    ids = tracker.update([box(102, 200), box(600, 200)], [0.3, 0.3])
    assert ids[0] == person and ids[1] == -1


def test_track_removed_after_max_lost():
    tracker = ByteTracker(max_lost=2)
    for _ in range(3):
        ids = tracker.update([box(100, 200)], [0.9])
    person = ids[0]
    for _ in range(3):  # max_lost(2)보다 오래 안 보임
        tracker.update(EMPTY_BOXES, EMPTY_SCORES)
    assert tracker.update([box(100, 200)], [0.9])[0] != person


def test_single_frame_noise_is_dropped():
    tracker = ByteTracker()
    tracker.update([box(100, 200)], [0.9])  # 한 프레임에만 나온 박스
    tracker.update(EMPTY_BOXES, EMPTY_SCORES)
    assert tracker.tracks == []


def test_track_clip_uses_flat_cache_format():
    frames = np.array([0, 1, 1, 2])
    boxes = np.array([box(100, 200), box(105, 200), box(500, 200), box(110, 200)], float)
    ids = track_clip(frames, boxes, np.full(4, 0.9), n_frames=3)
    assert ids[0] == ids[1] == ids[3]
    assert ids[2] not in (ids[0], -1)
