"""흡연 후보 검증기(H5)의 입력 고르기와 기준값 정하기. numpy만 쓰므로 CI에서 GPU 없이 검사한다.

흐름 (docs/preregistration.md 7.4)
1) 후보: 규칙 판정기가 낸 흡연 알림 하나(시점 하나, 트랙 하나, 프레임 하나).
2) 크롭 고르기 (select_crop)
   - 같은 사람이 보이는 시점: 시점 간 전역 ID가 같은 다른 카메라의 트랙. 전역 ID가 없으면 자기 트랙만 본다.
   - 시점마다 후보 시각 ±2초(6프레임) 안에서 손-입 신호가 가장 작은(손목이 코에 가장 가까운) 프레임을 고른다.
   - 그 프레임의 관절로 얼굴·손 크롭 박스를 만들고(face_hand_box), 크롭 면적이 가장 큰 시점을 쓴다.
     같은 사람을 여러 카메라가 볼 때, 가장 크게(가깝게) 찍힌 화면이 손가락의 담배를 알아보기 쉽다.
3) 검증기(VLM 또는 소형 분류기)가 크롭마다 점수를 낸다(높을수록 흡연).
4) 기준값: 점수가 기준값 미만인 후보를 지운다(filter는 msevents.pipeline.make_alarms가 한다).
   dev에서 검증 전보다 세션 재현율이 0.05 넘게 떨어지지 않는 기준값 가운데 시간당 오경보가 가장 적은 것을 고른다.

검증기는 이미 나온 후보를 지우기만 한다. 지운 후보 때문에 그 뒤 중복 방지 구간(smoke_window)이 풀리지는 않는다.
"""

from __future__ import annotations

import math

import numpy as np

from msevents.events import MATCH_TOL
from msevents.smoking import L_WRIST, NOSE, R_WRIST

L_ELBOW, R_ELBOW = 7, 8  # COCO 팔꿈치
HEAD_JOINTS = (0, 1, 2, 3, 4)  # COCO 코, 두 눈, 두 귀
MIN_CONF = 0.3
HAND_REACH = 0.35  # 손목에서 손끝 쪽으로 팔뚝(팔꿈치->손목) 길이의 35%만큼 더 본다(손가락에 든 담배까지 담기)
PAD = 0.3  # 크롭 여백: 얼굴·손을 담은 사각형 한 변의 30%씩 사방으로 넓힌다
MIN_SIDE = 0.25  # 크롭 한 변의 최소 길이: 사람 박스 높이의 25% (머리 하나보다 조금 큰 정도)
HEAD_FALLBACK = 0.2  # 머리 관절이 하나도 안 보이면 사람 박스 위쪽 20%를 머리로 본다


def best_frame(frames: list[int], hand_mouth: list, center: int, radius: int = MATCH_TOL) -> int | None:
    """트랙에서 center ±radius 프레임 안의, 손-입 신호가 가장 작은 프레임.

    신호가 같으면 center에 가까운 쪽, 그다음 이른 쪽. 그 구간에 트랙이 보이지만 신호가 모두 없으면(손목·코가 안 보임)
    center에 가장 가까운 프레임. 그 구간에 트랙이 안 보이면 None.
    """
    near = [(f, v) for f, v in zip(frames, hand_mouth) if abs(f - center) <= radius]
    if not near:
        return None
    valid = [(f, v) for f, v in near if v is not None and not math.isnan(v)]
    if valid:
        return min(valid, key=lambda fv: (fv[1], abs(fv[0] - center), fv[0]))[0]
    return min(near, key=lambda fv: (abs(fv[0] - center), fv[0]))[0]


def face_hand_box(kpt: np.ndarray, person_box: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """관절 (17, 3)과 사람 박스로 얼굴과 입 쪽 손을 담는 정사각형 크롭 박스 [x1, y1, x2, y2] (영상 안으로 자름).

    - 얼굴: 신뢰도 0.3 이상인 머리 관절(코·눈·귀). 하나도 없으면 사람 박스 위쪽 20%.
    - 손: 신뢰도 0.3 이상인 손목 가운데 코(없으면 얼굴 중심)에 가까운 쪽 하나. 팔꿈치가 보이면 손끝 쪽으로 조금 더 본다.
      손목이 안 보이면 얼굴만 담는다.
    - 두 부분을 담은 사각형의 긴 변에 여백을 더해 정사각형으로 만들고, 사람 박스 높이의 25%보다 작으면 늘린다.
    image_size: (가로, 세로) 픽셀
    """
    kpt = np.asarray(kpt, dtype=float).reshape(17, 3)
    x1, y1, x2, y2 = np.asarray(person_box, dtype=float)
    ok = kpt[:, 2] >= MIN_CONF
    head = [kpt[j, :2] for j in HEAD_JOINTS if ok[j]]
    if head:
        points = list(head)
        anchor = kpt[NOSE, :2] if ok[NOSE] else np.mean(head, axis=0)
    else:
        top = y1 + HEAD_FALLBACK * (y2 - y1)
        points = [np.array([x1, y1]), np.array([x2, top])]
        anchor = np.array([(x1 + x2) / 2, (y1 + top) / 2])
    hands = []
    for wrist, elbow in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
        if ok[wrist]:
            tip = kpt[wrist, :2]
            if ok[elbow]:
                tip = tip + HAND_REACH * (kpt[wrist, :2] - kpt[elbow, :2])
            hands.append((float(np.linalg.norm(kpt[wrist, :2] - anchor)), kpt[wrist, :2], tip))
    if hands:
        _, wrist_xy, tip_xy = min(hands, key=lambda h: h[0])
        points += [wrist_xy, tip_xy]
    pts = np.stack(points)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    side = max(float((hi - lo).max()) * (1 + 2 * PAD), MIN_SIDE * (y2 - y1), 2.0)
    cx, cy = (lo + hi) / 2
    w, h = image_size
    box = np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2])
    return np.clip(box, [0, 0, 0, 0], [w, h, w, h])


def box_area(box: np.ndarray) -> float:
    return float(max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0))


def detection_index(pose_frames: np.ndarray, pose_boxes: np.ndarray, frame: int, box: list[float],
                    tol: float = 1.0) -> int:
    """파이프라인 결과의 트랙 박스(소수 첫째 자리로 반올림)에 해당하는 포즈 캐시 탐지 줄 번호.

    파이프라인 결과에는 관절이 없어서, 크롭을 만들 때 같은 프레임에서 박스가 같은 탐지를 포즈 캐시에서 찾는다.
    """
    idx = np.flatnonzero(pose_frames == frame)
    if len(idx) == 0:
        raise KeyError(f"포즈 캐시에 {frame}번 프레임 탐지가 없다")
    diff = np.abs(pose_boxes[idx].astype(float) - np.asarray(box, dtype=float)).max(axis=1)
    k = int(np.argmin(diff))
    if diff[k] > tol:
        raise KeyError(f"{frame}번 프레임에서 박스 {box}와 같은 탐지가 없다 (가장 가까운 차이 {diff[k]:.2f})")
    return int(idx[k])


def same_person_tracks(session: list[dict], clip_id: str, track: int) -> list[tuple[dict, int, dict]]:
    """후보 트랙과 같은 사람으로 본 트랙들 [(클립 결과, 트랙 번호, 트랙)]. 자기 트랙이 첫째다.

    session: 같은 세션의 파이프라인 결과들(clip_id, camera, tracks). 전역 ID가 없으면 자기 트랙만 돌려준다.
    """
    own_clip = next(p for p in session if p["clip_id"] == clip_id)
    own = _track(own_clip, track)
    out = [(own_clip, track, own)]
    gid = own.get("global_id")
    if gid is None:
        return out
    for pred in sorted(session, key=lambda p: p["camera"]):
        if pred["clip_id"] == clip_id:
            continue
        for tid, tr in sorted(pred["tracks"].items(), key=lambda kv: int(kv[0])):
            if tr.get("global_id") == gid:
                out.append((pred, int(tid), tr))
    return out


def _track(pred: dict, track: int) -> dict:
    tracks = pred["tracks"]
    return tracks[track] if track in tracks else tracks[str(track)]


def select_crop(session: list[dict], clip_id: str, track: int, frame: int, poses: dict[str, dict],
                image_size: tuple[int, int], radius: int = MATCH_TOL) -> dict:
    """후보 하나의 검증기 입력(어느 시점, 어느 프레임, 어느 박스)을 고른다.

    poses: {clip_id: 포즈 캐시(frame, box, kpt)}. 같은 사람으로 본 시점들의 캐시가 있어야 한다.
    반환: {"crop_clip", "crop_track", "crop_frame", "crop_box", "crop_area", "n_views"}
    크롭 면적이 같으면 자기 시점, 그다음 카메라 코드 순으로 앞선 쪽.
    """
    options = []
    for rank, (pred, tid, tr) in enumerate(same_person_tracks(session, clip_id, track)):
        f = best_frame(tr["frames"], tr["hand_mouth"], frame, radius)
        if f is None:
            continue  # 이 시점에서는 후보 시각 근처에 안 보였다
        pose = poses[pred["clip_id"]]
        i = detection_index(pose["frame"], pose["box"], f, tr["boxes"][tr["frames"].index(f)])
        box = face_hand_box(pose["kpt"][i], pose["box"][i], image_size)
        options.append((-box_area(box), rank, {"crop_clip": pred["clip_id"], "crop_track": tid, "crop_frame": int(f),
                                               "crop_box": np.round(box, 1).tolist(), "crop_area": box_area(box)}))
    if not options:
        raise ValueError(f"{clip_id} 트랙 {track} {frame}번 프레임: 자기 트랙도 후보 시각 근처에 없다")
    best = min(options, key=lambda o: (o[0], o[1]))[2]
    return {**best, "n_views": len(options)}


def attach_verify_scores(preds: list[dict], scores: list[dict]) -> int:
    """검증 점수 [{"clip_id", "track", "frame", "score"}]를 파이프라인 결과의 트랙에 tr["verify"] = {프레임: 점수}로 붙인다.

    make_alarms는 rules["verify_threshold"]가 있으면 이 점수로 흡연 후보를 거른다. 붙인 점수 개수를 돌려준다.
    """
    by_clip = {p["clip_id"]: p for p in preds}
    n = 0
    for s in scores:
        tr = _track(by_clip[s["clip_id"]], int(s["track"]))
        tr.setdefault("verify", {})[int(s["frame"])] = float(s["score"])
        n += 1
    return n


def threshold_candidates(scores: list[float]) -> list[float]:
    """기준값 후보: 서로 다른 점수 사이의 가운데 값들과 -inf(아무것도 지우지 않음).

    점수 자체가 아니라 가운데 값을 쓰면, 고른 기준값이 dev 후보 하나에 딱 붙지 않아 새 데이터에서 덜 흔들린다.
    """
    u = np.unique(np.asarray(scores, dtype=float))
    mids = ((u[:-1] + u[1:]) / 2).tolist() if len(u) > 1 else []
    return [-math.inf, *mids, *([float(u[-1]) + 1.0] if len(u) else [])]


def choose_threshold(rows: list[dict], base_recall: float, max_drop: float = 0.05) -> dict | None:
    """기준값 고르기: 재현율이 base_recall - max_drop 이상인 행 가운데 시간당 오경보가 가장 적은 것.

    rows: [{"threshold", "recall", "fp_per_hour", ...}]. 동률이면 재현율이 높은 쪽, 그다음 낮은 기준값(덜 지우는 쪽).
    부동소수 오차로 경계의 행이 빠지지 않게 1e-9만큼 여유를 둔다.
    """
    ok = [r for r in rows if r["recall"] >= base_recall - max_drop - 1e-9]
    if not ok:
        return None
    return min(ok, key=lambda r: (r["fp_per_hour"], -r["recall"], r["threshold"]))
