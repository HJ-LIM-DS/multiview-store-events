"""흡연 후보 검증기(H5)의 크롭 고르기, 점수 거르기, 기준값 고르기 테스트 (numpy만)."""

import math

import numpy as np
import pytest

from msevents.event_eval import bootstrap_diff_ci
from msevents.pipeline import make_alarms
from msevents.verify import (
    attach_verify_scores,
    best_frame,
    box_area,
    choose_threshold,
    detection_index,
    face_hand_box,
    select_crop,
    threshold_candidates,
)

IMAGE = (1920, 1080)


def person_kpt(x: float, y: float, scale: float = 1.0, wrist_near_mouth: bool = True) -> np.ndarray:
    """(x, y)에 머리 꼭대기가 있는 서 있는 사람의 관절 (17, 3). scale은 사람 크기."""
    k = np.zeros((17, 3))
    s = scale
    k[0] = [x, y + 20 * s, 0.9]  # 코
    k[1], k[2] = [x - 5 * s, y + 15 * s, 0.9], [x + 5 * s, y + 15 * s, 0.9]  # 눈
    k[3], k[4] = [x - 10 * s, y + 18 * s, 0.9], [x + 10 * s, y + 18 * s, 0.9]  # 귀
    k[5], k[6] = [x - 25 * s, y + 50 * s, 0.9], [x + 25 * s, y + 50 * s, 0.9]  # 어깨
    k[7], k[8] = [x - 30 * s, y + 90 * s, 0.9], [x + 30 * s, y + 90 * s, 0.9]  # 팔꿈치
    k[9] = [x - 5 * s, y + 30 * s, 0.9] if wrist_near_mouth else [x - 35 * s, y + 130 * s, 0.9]  # 왼손목
    k[10] = [x + 35 * s, y + 130 * s, 0.9]  # 오른손목(아래)
    k[11], k[12] = [x - 20 * s, y + 140 * s, 0.9], [x + 20 * s, y + 140 * s, 0.9]  # 엉덩이
    return k


def test_best_frame_picks_smallest_signal_in_window():
    frames = [10, 11, 12, 13, 14, 30]
    hm = [0.5, 0.2, None, 0.2, 0.9, 0.0]
    assert best_frame(frames, hm, center=12, radius=6) == 11  # 0.2 동률이면 12에 가까운 쪽(둘 다 1), 그다음 이른 쪽
    assert best_frame(frames, hm, center=14, radius=6) == 13  # 같은 0.2지만 14에 더 가깝다
    assert best_frame(frames, [None] * 6, center=12, radius=6) == 12  # 신호가 없으면 가장 가까운 프레임
    assert best_frame(frames, hm, center=50, radius=6) is None  # 근처에 안 보임
    assert best_frame([1, 2], [math.nan, 0.4], center=1) == 2  # NaN은 신호 없음


def test_face_hand_box_covers_face_and_hand_tip():
    k = person_kpt(500, 300)
    person = np.array([460, 290, 540, 500])
    box = face_hand_box(k, person, IMAGE)
    # 얼굴 관절과 왼손목, 손끝 쪽 연장점(손목 + 0.35 x (손목 - 팔꿈치))을 모두 담는다
    tip = k[9, :2] + 0.35 * (k[9, :2] - k[7, :2])
    for x, y in [*k[:5, :2], k[9, :2], tip]:
        assert box[0] <= x <= box[2] and box[1] <= y <= box[3]
    assert np.isclose(box[2] - box[0], box[3] - box[1])  # 정사각형
    assert not (box[0] <= k[10, 0] <= box[2] and box[1] <= k[10, 1] <= box[3])  # 입에서 먼 손은 안 담는다


def test_face_hand_box_minimum_size_fallbacks_and_clipping():
    k = person_kpt(500, 300, wrist_near_mouth=False)
    k[9:11, 2] = 0.0  # 손목이 안 보이면 얼굴만
    person = np.array([400, 290, 600, 890])  # 키 600: 최소 한 변 150
    box = face_hand_box(k, person, IMAGE)
    assert np.isclose(box[2] - box[0], 150) and np.isclose(box[3] - box[1], 150)
    k[:, 2] = 0.0  # 관절이 하나도 안 보이면 사람 박스 위쪽 20%(머리 자리)를 담는다
    box = face_hand_box(k, person, IMAGE)
    assert box[0] <= 400 and box[2] >= 600 and box[1] <= 290 and box[3] >= 410
    edge = face_hand_box(person_kpt(5, 2), np.array([0, 0, 40, 200]), IMAGE)  # 영상 밖은 잘라낸다
    assert edge[0] == 0 and edge[1] == 0 and box_area(edge) > 0


def test_detection_index_matches_rounded_box():
    frames = np.array([3, 3, 4])
    boxes = np.array([[0, 0, 10, 20], [100.04, 50, 140, 150], [100, 50, 140, 150]], dtype=np.float32)
    assert detection_index(frames, boxes, 3, [100.0, 50.0, 140.0, 150.0]) == 1
    with pytest.raises(KeyError):
        detection_index(frames, boxes, 4, [0, 0, 10, 20])
    with pytest.raises(KeyError):
        detection_index(frames, boxes, 9, [0, 0, 10, 20])


def _clip(clip_id, camera, tracks):
    return {"clip_id": clip_id, "camera": camera, "n_frames": 100, "tracks": tracks}


def _pose(entries):
    """[(프레임, 박스, 관절)] -> 포즈 캐시 형식."""
    return {"frame": np.array([e[0] for e in entries]), "box": np.array([e[1] for e in entries], dtype=np.float32),
            "kpt": np.stack([e[2] for e in entries])}


def test_select_crop_uses_largest_view_of_same_person():
    small, big = person_kpt(500, 300, scale=1.0), person_kpt(800, 200, scale=3.0)
    box_s, box_b = [460, 290, 540, 450], [700, 180, 900, 650]
    ca = _clip("C_A", "CA", {1: {"frames": [10, 11, 12], "hand_mouth": [0.3, 0.1, 0.4], "boxes": [box_s] * 3,
                                 "global_id": 7}})
    cb = _clip("C_B", "CB", {
        4: {"frames": [11, 12], "hand_mouth": [0.5, 0.2], "boxes": [box_b] * 2, "global_id": 7},
        5: {"frames": [11], "hand_mouth": [0.0], "boxes": [[0, 0, 900, 1000]], "global_id": 8}})  # 다른 사람
    poses = {"C_A": _pose([(f, box_s, small) for f in (10, 11, 12)]),
             "C_B": _pose([(11, box_b, big), (12, box_b, big), (11, [0, 0, 900, 1000], big)])}
    out = select_crop([ca, cb], "C_A", 1, frame=11, poses=poses, image_size=IMAGE)
    assert (out["crop_clip"], out["crop_track"], out["crop_frame"], out["n_views"]) == ("C_B", 4, 12, 2)
    # 전역 ID가 없으면 자기 시점만 본다
    del ca["tracks"][1]["global_id"]
    out = select_crop([ca, cb], "C_A", 1, frame=11, poses=poses, image_size=IMAGE)
    assert (out["crop_clip"], out["crop_frame"], out["n_views"]) == ("C_A", 11, 1)


def _smoking_clip():
    """손이 5프레임마다 입에 오가는 트랙 하나: 기본 흡연 규칙(접근 4번 / 120프레임)으로 30번 프레임에 알림."""
    frames = list(range(40))
    hm = [0.2 if (f // 5) % 2 == 0 else 1.0 for f in frames]
    return {"n_frames": 40, "tracks": {1: {"frames": frames, "boxes": [[0, 0, 10, 20]] * 40, "hand_mouth": hm,
                                           "aid_frames": [], "aid_classes": {}, "stops": [], "entry": None}}}


def test_verify_threshold_filters_smoking_candidates():
    clip = {**_smoking_clip(), "clip_id": "C_A"}
    assert [a["frame"] for a in make_alarms(clip) if a["type"] == "smoking"] == [30]
    attach_verify_scores([clip], [{"clip_id": "C_A", "track": 1, "frame": 30, "score": 0.4}])
    assert [a["frame"] for a in make_alarms(clip, {"verify_threshold": 0.3})] == [30]
    assert make_alarms(clip, {"verify_threshold": 0.5}) == []
    clip["tracks"][1]["verify"] = {}
    with pytest.raises(KeyError):
        make_alarms(clip, {"verify_threshold": 0.5})


def test_threshold_candidates_and_choice():
    assert threshold_candidates([0.2, 0.8, 0.2, 0.5]) == [-math.inf, 0.35, 0.65, 1.8]
    rows = [{"threshold": -math.inf, "recall": 0.92, "fp_per_hour": 15.0},
            {"threshold": 0.35, "recall": 0.90, "fp_per_hour": 6.0},
            {"threshold": 0.50, "recall": 0.90, "fp_per_hour": 6.0},
            {"threshold": 0.65, "recall": 0.87, "fp_per_hour": 2.0},
            {"threshold": 1.80, "recall": 0.0, "fp_per_hour": 0.0}]
    assert choose_threshold(rows, base_recall=0.92)["threshold"] == 0.65  # 0.92 - 0.05 = 0.87 경계 포함
    assert choose_threshold(rows, base_recall=0.95)["threshold"] == 0.35  # 0.90 동률이면 낮은 기준값
    assert choose_threshold(rows, base_recall=2.0) is None


def test_bootstrap_diff_ci_paired():
    def unit(tp, fp):
        return {"smoking": {"n_gt": 2, "tp": tp, "fp": fp, "fp_other": fp, "dup": 0, "ignored": 0, "latency": []},
                "negative_frames": 3 * 3600}
    before = [unit(2, 3), unit(1, 2), unit(2, 0)]
    after = [unit(2, 1), unit(1, 0), unit(2, 0)]
    groups = ["s1", "s2", "s3"]
    diff, lo, hi = bootstrap_diff_ci(after, before, groups, "smoking", "fp_per_hour", n_boot=200)
    assert diff == pytest.approx(-4 / 3) and lo <= diff <= hi <= 0
    assert bootstrap_diff_ci(before, before, groups, "smoking", "recall", n_boot=50) == (0.0, 0.0, 0.0)
