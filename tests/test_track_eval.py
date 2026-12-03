"""정답 1명 기준 추적 지표 테스트."""

import numpy as np

from msevents.track_eval import evaluate_person, gt_person_boxes, ignore_frames

B = [0.0, 0.0, 10.0, 20.0]  # 정답과 예측에 같이 쓰는 박스 (IoU 1)
FAR = [100.0, 100.0, 110.0, 120.0]  # 정답과 겹치지 않는 박스


def _pred(rows):
    """[(프레임, 박스, 트랙ID), ...] -> 포즈 캐시 형식 배열 3개."""
    frames = np.array([r[0] for r in rows])
    boxes = np.array([r[1] for r in rows], dtype=float)
    ids = np.array([r[2] for r in rows])
    return frames, boxes, ids


def test_gt_fragments_with_same_identity_are_merged():
    people = [{"identity": "1", "frames": [0, 1], "boxes": [B, B]},
              {"identity": "1", "frames": [5], "boxes": [B]},
              {"identity": "2", "frames": [9], "boxes": [B]}]
    assert sorted(gt_person_boxes(people)) == [0, 1, 5]


def test_ignore_frames_only_for_short_gaps():
    assert ignore_frames([0, 1, 4, 20], max_gap=3) == {2, 3}  # 2~3은 공백 2프레임, 5~19는 15프레임이라 제외


def test_perfect_single_track():
    gt = {f: np.array(B) for f in range(4)}
    r = evaluate_person(gt, *_pred([(f, B, 7) for f in range(4)]))
    assert (r["recall"], r["fragments"], r["idf1"]) == (1.0, 1, 1.0)


def test_track_split_into_two_ids():
    gt = {f: np.array(B) for f in range(4)}
    r = evaluate_person(gt, *_pred([(0, B, 1), (1, B, 1), (2, B, 1), (3, B, 2)]))
    # 가장 긴 트랙(ID 1)이 3프레임 맞음 -> IDTP 3, IDFN 1, IDFP 0 -> IDF1 = 6/7
    assert r["fragments"] == 2 and r["idtp"] == 3 and abs(r["idf1"] - 6 / 7) < 1e-9


def test_track_drifting_to_other_place_counts_as_idfp_except_in_short_gaps():
    gt = {0: np.array(B), 1: np.array(B), 3: np.array(B)}  # 프레임 2는 짧은 라벨 공백
    rows = [(0, B, 1), (1, B, 1), (2, FAR, 1), (3, B, 1), (4, FAR, 1)]  # 프레임 4는 정답 범위 밖
    r = evaluate_person(gt, *_pred(rows), max_gap=2)
    assert r["idtp"] == 3 and r["idfp"] == 1  # 프레임 2는 무시, 프레임 4만 IDFP
