"""외형 임베딩으로 트랙을 잇는 부분(H2)과 그 평가. numpy만 쓰므로 CI에서 GPU 없이 검사한다.

임베딩은 포즈 캐시의 탐지(사람 박스) 한 줄마다 하나씩 미리 계산해 둔다(scripts/cache_embeddings.py).
여기서는 그 벡터만 받아 쓴다.

1) 시점 안 재연결(relink_ids): ByteTrack은 사람이 진열대 뒤로 사라졌다가 0.7~2.7초 뒤 나타나면 새 ID를 준다.
   먼저 끝난 트랙 A와 그 뒤 max_gap 프레임 안에 시작한 트랙 B의 평균 임베딩이 충분히 비슷하면 B를 A에 잇는다.
2) 시점 간 연결(link_views): 같은 세션의 다른 카메라에서 같은 시각에 보인 트랙끼리 임베딩이 비슷하면 같은 전역 ID를 준다.
   같은 카메라에서 동시에 보인 두 트랙은 다른 사람이므로 한 전역 ID에 넣지 않는다.
3) 평가: 탐지마다 '정답 인물 / 다른 사람 / 모름'을 정하고(detection_labels_*), 검색 mAP(retrieval_map)와
   시점 간 짝짓기 정밀도·재현율(pair_counts)을 잰다.
"""

from __future__ import annotations

import numpy as np

from msevents.bytetrack import iou_matrix

HEAD_EXPAND = 0.1  # 머리 점이 박스 안인지 볼 때 박스를 넓히는 비율 (smoke_seq와 같다)


def normalize(x: np.ndarray) -> np.ndarray:
    """행마다 길이 1로 나눈다. 길이가 0인 행은 그대로 둔다."""
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm > 0, norm, 1.0)


def track_means(ids: np.ndarray, emb: np.ndarray) -> dict[int, np.ndarray]:
    """트랙마다 탐지 임베딩(길이 1로 맞춘 것)의 평균을 다시 길이 1로 맞춘 대표 벡터."""
    emb = normalize(emb)
    return {int(t): normalize(emb[ids == t].mean(axis=0)) for t in np.unique(ids[ids >= 0])}


def relink_ids(frames: np.ndarray, ids: np.ndarray, emb: np.ndarray, sim_threshold: float,
               max_gap: int) -> np.ndarray:
    """시점 안 재연결. 탐지별 트랙 ID를 받아, 이어 붙인 뒤의 트랙 ID(이어진 트랙들의 첫 트랙 번호)를 돌려준다.

    후보: 트랙 A가 끝난 뒤 1~max_gap 프레임 안에 트랙 B가 시작하고, 두 대표 벡터의 코사인 유사도가 sim_threshold 이상.
    유사도가 높은 후보부터 받아들이되, 트랙마다 앞뒤로 하나씩만 잇는다(A의 다음은 하나, B의 앞도 하나).
    B는 A가 끝난 뒤에 시작하므로 이어진 트랙끼리 시간이 겹치지 않는다.
    """
    frames, ids = np.asarray(frames), np.asarray(ids)
    means = track_means(ids, emb)
    span = {t: (int(frames[ids == t].min()), int(frames[ids == t].max())) for t in means}
    candidates = []
    for a, (_, a_end) in span.items():
        for b, (b_start, _) in span.items():
            if 0 < b_start - a_end <= max_gap:
                sim = float(means[a] @ means[b])
                if sim >= sim_threshold:
                    candidates.append((-sim, a, b))
    nxt, prev = {}, {}
    for _, a, b in sorted(candidates):  # 유사도 내림차순, 동률이면 트랙 번호 순
        if a not in nxt and b not in prev:
            nxt[a], prev[b] = b, a
    root = {}
    for t in sorted(span, key=lambda t: span[t][0]):  # 앞 트랙이 항상 먼저 시작하므로 시작 순으로 채운다
        root[t] = root[prev[t]] if t in prev else t
    return np.array([root.get(int(i), int(i)) if i >= 0 else -1 for i in ids], dtype=int)


def link_views(tracks: list[dict], sim_threshold: float, min_overlap: int = 3) -> list[int]:
    """같은 세션 트랙들의 전역 ID (0부터). tracks: [{"view", "frames"(정렬된 프레임 번호), "emb"(대표 벡터)}].

    후보: 다른 카메라의 두 트랙이 min_overlap 프레임 이상 함께 보이고, 대표 벡터의 유사도가 sim_threshold 이상.
    유사도가 높은 후보부터 두 묶음을 합치되, 합친 묶음 안에 같은 카메라의 트랙 둘이 시간이 겹치면 합치지 않는다.
    """
    n = len(tracks)
    frames = [np.asarray(t["frames"], dtype=int) for t in tracks]
    span = [(f.min(), f.max()) if len(f) else (0, -1) for f in frames]
    emb = normalize(np.stack([t["emb"] for t in tracks])) if n else np.zeros((0, 1))
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            if tracks[i]["view"] == tracks[j]["view"]:
                continue
            if len(np.intersect1d(frames[i], frames[j], assume_unique=True)) < min_overlap:
                continue
            sim = float(emb[i] @ emb[j])
            if sim >= sim_threshold:
                candidates.append((-sim, i, j))
    group = list(range(n))
    members = {i: [i] for i in range(n)}

    def conflict(ga: int, gb: int) -> bool:
        for a in members[ga]:
            for b in members[gb]:
                if tracks[a]["view"] == tracks[b]["view"] and span[a][0] <= span[b][1] and span[b][0] <= span[a][1]:
                    return True
        return False

    for _, i, j in sorted(candidates):
        gi, gj = group[i], group[j]
        if gi == gj or conflict(gi, gj):
            continue
        keep, drop = min(gi, gj), max(gi, gj)
        moved = members.pop(drop)
        for m in moved:
            group[m] = keep
        members[keep] += moved
    renumber = {g: k for k, g in enumerate(sorted(set(group)))}
    return [renumber[g] for g in group]


# ---------------------------------------------------------------- 평가

def detection_labels_boxes(frames: np.ndarray, boxes: np.ndarray, gt: dict[int, np.ndarray],
                           pos_iou: float = 0.5, neg_iou: float = 0.1) -> np.ndarray:
    """이동약자 클립: 탐지마다 1(정답 인물과 IoU pos_iou 이상), 0(그 프레임에 정답이 있는데 IoU neg_iou 미만인 다른 사람),
    -1(모름: 정답 박스가 없는 프레임이거나 IoU가 애매함)."""
    out = np.full(len(frames), -1, dtype=np.int8)
    for k, (f, box) in enumerate(zip(np.asarray(frames).tolist(), np.asarray(boxes, dtype=float))):
        if f not in gt:
            continue
        iou = iou_matrix(gt[f][None], box[None])[0, 0]
        out[k] = 1 if iou >= pos_iou else 0 if iou < neg_iou else -1
    return out


def detection_labels_heads(frames: np.ndarray, boxes: np.ndarray, heads: dict[int, np.ndarray]) -> np.ndarray:
    """흡연 클립: 그 프레임에 정답 흡연자의 머리 점이 있을 때, 머리 점을 담은 박스가 하나뿐이면 그 박스는 1,
    담지 않은 박스는 0. 여러 박스가 머리 점을 담으면(사람이 겹침) 그 박스들은 -1. 머리 점이 없는 프레임은 모두 -1."""
    frames = np.asarray(frames)
    boxes = np.asarray(boxes, dtype=float)
    out = np.full(len(frames), -1, dtype=np.int8)
    for f, head in heads.items():
        idx = np.flatnonzero(frames == f)
        if len(idx) == 0:
            continue
        b = boxes[idx]
        w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        inside = ((b[:, 0] - HEAD_EXPAND * w <= head[0]) & (head[0] <= b[:, 2] + HEAD_EXPAND * w)
                  & (b[:, 1] - HEAD_EXPAND * h <= head[1]) & (head[1] <= b[:, 3] + HEAD_EXPAND * h))
        out[idx] = np.where(inside, 1 if inside.sum() == 1 else -1, 0)
    return out


def appearance_segments(gt_frames: list[int], frames: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """정답 프레임을 공백 max_gap 프레임 초과마다 끊어 '한 번 보인 구간' 번호를 매기고, 각 탐지 프레임의 구간 번호를 준다.
    재등장(같은 카메라에서 끊겼다 다시 보임)을 가려내는 데 쓴다. 정답 프레임이 아니면 -1."""
    seg_of, seg, last = {}, -1, None
    for f in sorted(gt_frames):
        if last is None or f - last > max_gap:
            seg += 1
        seg_of[f], last = seg, f
    return np.array([seg_of.get(int(f), -1) for f in frames], dtype=int)


def _ap(scores: np.ndarray, positive: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    hits = positive[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def retrieval_map(emb: np.ndarray, label: np.ndarray, view: np.ndarray, segment: np.ndarray,
                  query: np.ndarray) -> dict:
    """한 세션의 탐지들로 '같은 사람 찾기' 평균 정밀도(mAP)를 잰다.

    질의: query가 참인 정답 인물 탐지. 갤러리: 같은 세션의 정답 인물(1)과 다른 사람(0) 탐지.
    질의와 같은 카메라·같은 구간의 정답 탐지는 갤러리에서 뺀다(바로 옆 프레임이라 너무 쉽다).
    - all:      나머지 정답 탐지가 모두 양성
    - cross:    다른 카메라의 정답 탐지만 양성 (같은 카메라 정답 탐지는 갤러리에서 뺀다)
    - reappear: 같은 카메라의 다른 구간 정답 탐지만 양성 (다른 카메라 정답 탐지는 갤러리에서 뺀다)
    반환: {종류: (AP 합, 질의 수)} — 세션들을 더한 뒤 나눠 전체 mAP를 낸다.
    """
    emb = normalize(emb)
    pos, neg = label == 1, label == 0
    out = {"all": [0.0, 0], "cross": [0.0, 0], "reappear": [0.0, 0]}
    for q in np.flatnonzero(query & pos):
        same_place = pos & (view == view[q]) & (segment == segment[q])
        other_view = pos & (view != view[q])
        same_view_other = pos & (view == view[q]) & (segment != segment[q])
        sims = emb @ emb[q]
        for kind, positive in (("all", other_view | same_view_other), ("cross", other_view),
                               ("reappear", same_view_other)):
            if not positive.any():
                continue
            gallery = (positive | neg) & ~same_place
            out[kind][0] += _ap(sims[gallery], positive[gallery])
            out[kind][1] += 1
    return {k: tuple(v) for k, v in out.items()}


def track_identity(labels: np.ndarray, min_count: int = 3) -> int:
    """트랙 하나의 탐지 라벨들 -> 1(정답 인물의 트랙), 0(다른 사람의 트랙), -1(애매해서 평가에서 뺌).

    정답 인물: 1이 min_count개 이상이고 라벨이 정해진 탐지의 절반 이상.
    다른 사람: 0이 min_count개 이상이고 1이 10% 이하.
    """
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    if pos >= min_count and pos >= 0.5 * (pos + neg):
        return 1
    if neg >= min_count and pos <= 0.1 * (pos + neg):
        return 0
    return -1


def pair_counts(tracks: list[dict], gids: list[int], idents: list[int], min_overlap: int = 3) -> dict:
    """한 세션에서 시점 간 연결의 짝 단위 개수. 다른 카메라에서 min_overlap 프레임 이상 함께 보인 트랙 쌍만 센다.

    - 참 쌍: 둘 다 정답 인물의 트랙. 거짓 쌍: 하나는 정답 인물, 하나는 다른 사람.
      둘 다 다른 사람인 쌍은 같은 사람인지 알 수 없어(라벨 없음) 세지 않는다. 애매한 트랙(-1)도 뺀다.
    - tp: 같은 전역 ID인 참 쌍, fp: 같은 전역 ID인 거짓 쌍, n_true: 참 쌍 수.
    """
    frames = [np.asarray(t["frames"], dtype=int) for t in tracks]
    c = {"tp": 0, "fp": 0, "n_true": 0}
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            if tracks[i]["view"] == tracks[j]["view"] or -1 in (idents[i], idents[j]):
                continue
            if idents[i] == 0 and idents[j] == 0:
                continue
            if len(np.intersect1d(frames[i], frames[j], assume_unique=True)) < min_overlap:
                continue
            true_pair = idents[i] == 1 and idents[j] == 1
            linked = gids[i] == gids[j]
            c["n_true"] += int(true_pair)
            c["tp"] += int(true_pair and linked)
            c["fp"] += int(linked and not true_pair)
    return c
