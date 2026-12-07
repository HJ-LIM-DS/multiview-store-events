"""학습형 흡연 판정기(H6)의 입력과 정답 만들기. numpy만 쓰므로 CI에서 GPU 없이 검사한다.

입력 (트랙 하나, 클립 길이 n_frames의 시간축)
- 프레임마다 특징 55개: 관절 17개의 (x, y)를 사람 박스 중심 기준·박스 높이로 나눈 값 34개, 관절 신뢰도 17개,
  손-입 신호(규칙 판정기와 같은 값) 1개와 그 값이 있는지 1개, 트랙이 그 프레임에 보이는지 1개, 박스 높이/영상 높이 1개.
  신뢰도 0.3 미만 관절의 좌표는 0으로 둔다(신뢰도 값으로 '안 보임'을 알 수 있다).
- 트랙이 안 보이는 프레임은 모두 0이고 '보임' 값이 0이다.
- 모델은 프레임 t에서 끝나는 최근 40초(120프레임) 창을 보고 "지금 이 사람이 흡연 중인가"의 점수를 낸다.

정답 (트랙의 프레임마다 1 / 0 / -1(학습에 안 씀)). 평가 정의(event_eval)와 맞춘다.
- 이동약자 클립: 모든 프레임 0.
- 흡연 클립:
  - 흡연 구간 [시작, 끝] 안: 정답 흡연자의 머리 관절이 그 프레임 트랙 박스(10% 넓힘) 안에 있으면 1, 밖이면 0(다른 사람).
    머리 관절 라벨이 없는 프레임은, 그 트랙이 구간 안에서 대부분(절반 이상, 3프레임 이상) 흡연자였으면 1, 아니면 -1.
  - 첫 흡연 시작 2초 전보다 앞: 0 (같은 흡연자의 흡연 전 동작도 음성이다. 평가의 '음성 시간'과 같다).
  - 그 밖(시작 직전 2초, 끝난 뒤): -1. 평가에서도 끝난 뒤 알림은 세지 않는다.
"""

from __future__ import annotations

import numpy as np

from msevents.event_eval import gt_head_points
from msevents.events import MATCH_TOL
from msevents.smoking import hand_mouth_signal

N_FEATURES = 55
MIN_CONF = 0.3
HEAD_EXPAND = 0.1


def joint_features(kpts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """관절 (n, 17, 3)과 박스 (n, 4) -> 박스 기준으로 정규화한 좌표 34개 + 신뢰도 17개 (n, 51)."""
    kpts = np.asarray(kpts, dtype=float).reshape(-1, 17, 3)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    center = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    xy = (kpts[..., :2] - center[:, None, :]) / height[:, None, None]
    conf = kpts[..., 2]
    xy[conf < MIN_CONF] = 0.0
    return np.concatenate([xy.reshape(len(kpts), 34), conf], axis=1)


def track_features(kpts: np.ndarray, boxes: np.ndarray, frames: np.ndarray, n_frames: int,
                   image_height: float) -> np.ndarray:
    """트랙 하나의 탐지들 -> 클립 시간축의 특징 (n_frames, 55). 안 보이는 프레임은 0."""
    out = np.zeros((n_frames, N_FEATURES), dtype=np.float32)
    if len(frames) == 0:
        return out
    hm = hand_mouth_signal(kpts)
    feats = np.concatenate([
        joint_features(kpts, boxes),
        np.nan_to_num(hm, nan=0.0)[:, None],
        (~np.isnan(hm)).astype(float)[:, None],
        np.ones((len(frames), 1)),
        ((boxes[:, 3] - boxes[:, 1]) / image_height)[:, None],
    ], axis=1)
    keep = (frames >= 0) & (frames < n_frames)
    out[frames[keep]] = feats[keep]
    return out


def _head_inside(box: np.ndarray, head: np.ndarray) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return bool(box[0] - HEAD_EXPAND * w <= head[0] <= box[2] + HEAD_EXPAND * w
                and box[1] - HEAD_EXPAND * h <= head[1] <= box[3] + HEAD_EXPAND * h)


def frame_labels(frames: np.ndarray, boxes: np.ndarray, ann: dict, scenario: str, n_frames: int,
                 tol: int = MATCH_TOL) -> np.ndarray:
    """트랙 하나의 프레임별 정답 (n_frames,): 1 흡연, 0 음성, -1 학습에 안 씀. 트랙이 안 보이는 프레임도 -1."""
    labels = np.full(n_frames, -1, dtype=np.int8)
    frames = np.asarray(frames, dtype=int)
    if scenario != "smoking":
        labels[frames] = 0
        return labels
    events = ann.get("smoking", [])
    if not events:
        labels[frames] = 0
        return labels
    heads = gt_head_points(ann)
    first_start = min(e["start"] for e in events)
    in_event = [any(e["start"] <= f <= e["end"] for e in events) for f in frames]
    # 이 트랙이 흡연 구간 안에서 대부분 흡연자였는가 (머리 라벨이 빈 프레임을 채울 때 쓴다)
    checks = [_head_inside(b, heads[f]) for f, b, inside in zip(frames, boxes, in_event) if inside and f in heads]
    mostly_smoker = len(checks) >= 3 and np.mean(checks) >= 0.5
    for f, b, inside in zip(frames, np.asarray(boxes, dtype=float), in_event):
        if inside:
            if f in heads:
                labels[f] = 1 if _head_inside(b, heads[f]) else 0
            elif mostly_smoker:
                labels[f] = 1
        elif f < first_start - tol:
            labels[f] = 0
    return labels


def attach_scores(preds: list[dict], clip_id: np.ndarray, track: np.ndarray, track_index: np.ndarray,
                  frame: np.ndarray, score: np.ndarray) -> float:
    """학습형 판정기의 (트랙, 프레임) 점수를 파이프라인 결과(pred)의 트랙에 smoke_score 목록으로 붙인다.

    clip_id·track은 smoke_seq 파일의 트랙별 값, track_index·frame·score는 점수 목록이다.
    추적 설정이 같아 트랙 번호가 같다. 점수가 붙은 트랙 프레임의 비율을 돌려준다(1.0이어야 정상).
    재연결한 결과는 트랙마다 재연결 전 트랙 번호 목록(tr["parts"])이 있다. 이어진 트랙들은 시간이 겹치지 않으므로
    각 트랙의 점수를 프레임 기준으로 합쳐 붙인다.
    """
    lookup: dict[tuple[str, int], dict[int, float]] = {}
    for i, f, s in zip(track_index.tolist(), frame.tolist(), score.tolist()):
        lookup.setdefault((str(clip_id[i]), int(track[i])), {})[f] = s
    n = hit = 0
    for pred in preds:
        for tid, tr in pred["tracks"].items():
            m = {}
            for part in tr.get("parts", [int(tid)]):
                m.update(lookup.get((pred["clip_id"], int(part)), {}))
            tr["smoke_score"] = [m.get(f) for f in tr["frames"]]
            n += len(tr["frames"])
            hit += sum(v is not None for v in tr["smoke_score"])
    return hit / n if n else 1.0


def windows(x: np.ndarray, t: np.ndarray, length: int = 120) -> np.ndarray:
    """시간축 특징 x (n_frames, F)에서 프레임 t마다 t에서 끝나는 length 길이 창 (len(t), length, F).

    클립 시작 전은 0으로 채운다(아무도 안 보인 것과 같다). 학습 코드는 같은 일을 torch로 묶음 단위로 한다.
    """
    padded = np.concatenate([np.zeros((length - 1, x.shape[1]), dtype=x.dtype), x])
    idx = np.asarray(t)[:, None] + np.arange(length)[None, :]
    return padded[idx]
