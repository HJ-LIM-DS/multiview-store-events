"""외형 임베딩 재연결·시점 간 연결과 그 평가 테스트 (가짜 임베딩, numpy만)."""

import numpy as np

from msevents.pipeline import assign_global_ids
from msevents.reid import (
    appearance_segments,
    detection_labels_boxes,
    detection_labels_heads,
    link_views,
    normalize,
    pair_counts,
    relink_ids,
    retrieval_map,
    track_identity,
)

A, B, C = np.eye(3, dtype=np.float32)  # 서로 다른 세 사람의 외형


def test_relink_joins_similar_track_within_gap_and_keeps_others():
    # 트랙 1(사람 A) 0~4프레임, 트랙 2(사람 A) 8~10, 트랙 3(사람 B) 6~9, 트랙 4(사람 A) 30~31(공백이 김)
    frames = np.array([0, 1, 2, 3, 4, 8, 9, 10, 6, 7, 8, 9, 30, 31])
    ids = np.array([1] * 5 + [2] * 3 + [3] * 4 + [4] * 2)
    emb = np.stack([A] * 8 + [B] * 4 + [A] * 2)
    out = relink_ids(frames, ids, emb, sim_threshold=0.8, max_gap=6)
    assert out.tolist() == [1] * 8 + [3] * 4 + [4] * 2


def test_relink_takes_best_match_once_and_chains():
    # 트랙 1(A) 뒤에 트랙 2(A 비슷)와 트랙 3(A 똑같음)이 같이 시작하면 더 비슷한 3을 잇고, 3 뒤의 트랙 4(A)도 잇는다
    a2 = normalize(A + 0.3 * B)
    frames = np.array([0, 1, 3, 3, 6])
    ids = np.array([1, 1, 2, 3, 4])
    emb = np.stack([A, A, a2, A, A])
    out = relink_ids(frames, ids, emb, sim_threshold=0.5, max_gap=3)
    assert out.tolist() == [1, 1, 2, 1, 1]


def test_relink_ignores_untracked_detections():
    out = relink_ids(np.array([0, 0]), np.array([-1, 5]), np.stack([A, A]), 0.5, 3)
    assert out.tolist() == [-1, 5]


def test_link_views_merges_same_person_across_views_but_not_within_view():
    tracks = [
        {"view": "CA", "frames": list(range(10)), "emb": A},
        {"view": "CB", "frames": list(range(5, 15)), "emb": A},
        {"view": "CB", "frames": list(range(10)), "emb": normalize(A + 0.2 * C)},  # CB에서 1번 트랙과 동시에 보임
        {"view": "CC", "frames": list(range(10)), "emb": B},
        {"view": "CC", "frames": list(range(50, 60)), "emb": A},  # 다른 시점과 함께 보인 적 없음
    ]
    gids = link_views(tracks, sim_threshold=0.8, min_overlap=3)
    assert gids[0] == gids[1]  # 가장 비슷한 쌍이 먼저 묶인다
    assert gids[2] != gids[1]  # 같은 카메라에서 시간이 겹치는 트랙은 한 사람이 될 수 없다
    assert len({gids[0], gids[3], gids[4]}) == 3


def test_assign_global_ids_writes_ids_into_tracks():
    clips = [{"camera": "CA", "tracks": {1: {"frames": [0, 1, 2, 3], "emb": A.tolist()}}},
             {"camera": "CB", "tracks": {7: {"frames": [1, 2, 3], "emb": A.tolist()},
                                         8: {"frames": [1, 2, 3], "emb": B.tolist()}}}]
    assign_global_ids(clips, sim_threshold=0.9)
    g = [clips[0]["tracks"][1]["global_id"], clips[1]["tracks"][7]["global_id"], clips[1]["tracks"][8]["global_id"]]
    assert g[0] == g[1] != g[2]


def test_detection_labels_from_boxes_and_heads():
    gt = {0: np.array([0, 0, 10, 20.0])}
    frames = np.array([0, 0, 0, 1])
    boxes = np.array([[0, 0, 10, 20], [0, 0, 10, 6], [50, 50, 60, 70], [0, 0, 10, 20.0]])
    assert detection_labels_boxes(frames, boxes, gt).tolist() == [1, -1, 0, -1]  # IoU 1, 0.3(애매), 0, 정답 없음
    heads = {0: np.array([5.0, 2.0])}
    one = detection_labels_heads(frames, boxes, heads)
    assert one.tolist() == [-1, -1, 0, -1]  # 머리 점이 두 박스 안이라 둘 다 모름
    assert detection_labels_heads(frames[[0, 2]], boxes[[0, 2]], heads).tolist() == [1, 0]


def test_appearance_segments_split_on_long_gaps():
    seg = appearance_segments([0, 1, 2, 3, 10, 11], np.array([0, 3, 10, 5]), max_gap=3)
    assert seg.tolist() == [0, 0, 1, -1]


def test_retrieval_map_counts_cross_view_and_reappearance():
    # 정답 인물: CA 구간 0(질의), CA 구간 1(재등장), CB 구간 0(다른 시점). 다른 사람 1명.
    emb = np.stack([A, A, normalize(A + 0.5 * B), normalize(B + 0.2 * A), A])
    label = np.array([1, 1, 1, 0, 1])
    view = np.array(["CA", "CA", "CB", "CA", "CA"])
    seg = np.array([0, 1, 0, -1, 0])
    query = np.array([True, False, False, False, False])
    r = retrieval_map(emb, label, view, seg, query)
    assert r["reappear"] == (1.0, 1)  # 같은 구간의 마지막 탐지는 갤러리에서 빠지고, 재등장이 1위
    assert r["cross"] == (1.0, 1)  # 다른 사람보다 다른 시점의 정답이 더 비슷하다
    assert r["all"][1] == 1 and np.isclose(r["all"][0], 1.0)


def test_track_identity_and_pair_counts():
    assert track_identity(np.array([1, 1, 1, 0])) == 1
    assert track_identity(np.array([0, 0, 0, -1, -1])) == 0
    assert track_identity(np.array([1, 0, 0, 0])) == -1  # 1이 25%: 애매
    tracks = [{"view": "CA", "frames": [0, 1, 2]}, {"view": "CB", "frames": [0, 1, 2]},
              {"view": "CC", "frames": [0, 1, 2]}, {"view": "CC", "frames": [10, 11, 12]}]
    idents = [1, 1, 0, 1]
    c = pair_counts(tracks, gids=[0, 0, 0, 1], idents=idents, min_overlap=3)
    # 함께 보인 쌍: (0,1) 참·연결, (0,2) 거짓·연결, (1,2) 거짓·연결. 3번 트랙은 함께 보인 적 없음
    assert c == {"tp": 1, "fp": 2, "n_true": 1}
