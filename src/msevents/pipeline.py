"""시점(카메라 한 대) 단위 판정 파이프라인.

두 단계로 나눈다.
1) process_clip: 무거운 계산. 추적, 보조기구 연결, 트랙별 손-입 신호, 트랙별 정지·입장 후보를 구해 저장한다.
   게이트 기준(min_aid_frames)이나 흡연 규칙 수치에 따라 달라지지 않는 것만 계산한다.
2) make_alarms: 가벼운 계산. 저장된 결과에 게이트 기준과 흡연 규칙 수치를 적용해 알림을 만든다.
   dev에서 수치를 바꿔 가며 평가할 때 영상이나 추적을 다시 돌리지 않아도 된다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from msevents.bytetrack import track_clip
from msevents.config import REPO_ROOT
from msevents.events import entry_frame, stop_events
from msevents.mobility import aid_evidence, aid_near, confirm_frame
from msevents.reid import link_views, relink_ids, track_means
from msevents.smoking import alarm_frames, hand_mouth_signal, threshold_alarms

DEFAULT_TRACKER = {"high": 0.5, "low": 0.1, "new_track": 0.6, "match_iou": 0.2, "max_lost": 10}
# 기본값은 사전 등록한 MVP 베이스라인(configs/rules/mvp.yaml)과 같다. 실험은 규칙 설정 파일로 값을 준다.
DEFAULT_RULES = {
    "min_aid_frames": 9,  # 교통약자 확정에 필요한 보조기구 연결 프레임 수 (dev에서 정함)
    "smoke_near": 0.5, "smoke_far": 0.75, "smoke_window": 120, "smoke_k": 4,  # 흡연 규칙 (dev에서 정함)
    # 아래는 3주 차에 더한 선택 항목이다. 기본값은 베이스라인 동작(끔)이라 베이스라인 결과가 바뀌지 않는다.
    "recent_aid_window": 0,  # 15이면 알림 시각 ±15프레임(5초) 안에 보조기구 연결이 있어야 교통약자 알림 (0: 끔)
    "smoke_source": "rule",  # 흡연 후보 생성기: rule(손-입 접근 횟수) 또는 learned(트랙의 smoke_score, H6)
    "smoke_threshold": 0.5,  # learned일 때 알림 기준값 (dev에서 정함)
    "smoke_min_views": 1,  # 융합 평가에서 흡연 알림에 필요한 시점 수 (2: 2시점 동의 대조군, 카메라 1대 세션은 그대로)
    "fusion": "time",  # 융합 묶음 기준: time(시각만, 베이스라인) 또는 identity(같은 전역 ID + 시각, 최종 시스템)
    # 흡연 후보 검증(H5): 값이 있으면 트랙의 검증 점수(tr["verify"][프레임])가 이 값 미만인 흡연 후보를 지운다(None: 끔)
    "verify_threshold": None,
}


def load_rules(path: str | Path | None) -> dict:
    """규칙 설정 파일(configs/rules/*.yaml)의 rules 항목을 기본값 위에 덮어써서 돌려준다."""
    rules = dict(DEFAULT_RULES)
    if path:
        path = Path(path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        rules.update(yaml.safe_load(path.read_text(encoding="utf-8"))["rules"])
    return rules


def process_clip(pose: dict, aids: dict | None, zones: list[np.ndarray], tracker: dict | None = None,
                 emb: np.ndarray | None = None, relink: dict | None = None) -> dict:
    """한 클립의 추적·연결·신호·이벤트 후보를 계산한다.

    pose: 포즈 캐시 (frame, box, score, kpt, n_frames)
    aids: 보조기구 탐지 (frame, box, cls). 점수 기준은 이미 적용된 상태. None이면 보조기구 없음
    zones: 이 카메라의 출입구 구역 다각형 목록 (없으면 입장 판정 안 함)
    emb: 포즈 캐시 탐지마다의 외형 임베딩 (탐지 수, D). 있으면 트랙마다 대표 벡터("emb")를 저장한다(시점 간 연결용)
    relink: {"sim_threshold", "max_gap"}. 주면 추적 뒤 외형 임베딩으로 끊긴 트랙을 잇는다(H2, emb 필요)
    """
    n_frames = int(pose["n_frames"])
    base_ids = track_clip(pose["frame"], pose["box"], pose["score"], n_frames, **(tracker or DEFAULT_TRACKER))
    ids = base_ids
    if relink is not None:
        ids = relink_ids(pose["frame"], base_ids, emb, relink["sim_threshold"], relink["max_gap"])
    means = track_means(ids, emb) if emb is not None else {}
    signal = hand_mouth_signal(pose["kpt"])

    evidence = {}
    if aids is not None and len(aids["frame"]):
        evidence = aid_evidence(pose["frame"], pose["box"], ids, aids["frame"], aids["box"], aids["cls"])

    tracks = {}
    for tid in np.unique(ids[ids >= 0]):
        idx = np.flatnonzero(ids == tid)
        idx = idx[np.argsort(pose["frame"][idx], kind="stable")]
        frames, boxes = pose["frame"][idx].astype(int), pose["box"][idx].astype(float)
        ev = evidence.get(int(tid), {"frames": [], "classes": {}})
        tracks[int(tid)] = {
            "frames": frames.tolist(),
            "boxes": np.round(boxes, 1).tolist(),
            "hand_mouth": [None if np.isnan(v) else round(float(v), 4) for v in signal[idx]],
            "aid_frames": ev["frames"],
            "aid_classes": dict(ev["classes"]),
            "stops": stop_events(frames, boxes),
            "entry": entry_frame(frames, boxes, zones),
        }
        if means:
            tracks[int(tid)]["emb"] = np.round(means[int(tid)], 4).tolist()
        if relink is not None:
            # 재연결 전 ByteTrack 트랙 번호들. 학습형 흡연 점수(H6)는 재연결 전 트랙으로 계산했으므로
            # 이 번호로 점수를 찾아 붙인다(msevents.smoke_seq.attach_scores).
            tracks[int(tid)]["parts"] = sorted(int(p) for p in np.unique(base_ids[idx]))
    return {"n_frames": n_frames, "tracks": tracks}


def assign_global_ids(clips: list[dict], sim_threshold: float, min_overlap: int = 3) -> None:
    """같은 세션의 클립 결과들(트랙마다 "emb"가 있어야 함)에 시점 간 전역 ID(tr["global_id"])를 붙인다.

    전역 ID는 알림 중복 제거(융합)와 VLM 크롭 시점 고르기에만 쓴다. 교통약자 확정은 시점별 트랙으로만 한다.
    """
    items = [(clip, tr) for clip in clips for tr in clip["tracks"].values()]
    gids = link_views([{"view": clip["camera"], "frames": tr["frames"], "emb": np.asarray(tr["emb"])}
                       for clip, tr in items], sim_threshold, min_overlap)
    for (_, tr), g in zip(items, gids):
        tr["global_id"] = int(g)


def track_box_at(track: dict, frame: int) -> np.ndarray | None:
    """트랙의 특정 프레임 박스. 그 프레임에 없으면 None."""
    try:
        return np.asarray(track["boxes"][track["frames"].index(frame)], dtype=float)
    except ValueError:
        return None


def make_alarms(clip: dict, rules: dict | None = None) -> list[dict]:
    """process_clip 결과에 규칙 수치를 적용해 알림 목록을 만든다.

    알림 하나: {"type": entry|stop|smoking, "track", "frame": 이벤트 시각, "end", "alarm_frame": 알림을 낼 수 있는 시각,
               "box": 이벤트 시각의 트랙 박스, "global_id": 시점 간 전역 ID(H2 연결 결과가 있을 때만)}
    교통약자 알림은 이벤트 시각과 교통약자 확정 시각 중 늦은 쪽에 나간다(확정 전에는 알릴 수 없다).
    """
    rules = {**DEFAULT_RULES, **(rules or {})}
    n_frames = clip["n_frames"]
    alarms = []
    for tid, tr in clip["tracks"].items():
        extra = {"global_id": tr["global_id"]} if tr.get("global_id") is not None else {}
        confirm = confirm_frame(tr["aid_frames"], rules["min_aid_frames"])
        if confirm is not None:
            candidates = [("stop", s["frame"], s["end"]) for s in tr["stops"]]
            if tr["entry"] is not None:
                candidates.append(("entry", tr["entry"], tr["entry"]))
            window = rules["recent_aid_window"]
            for kind, frame, end in candidates:
                if window and not aid_near(tr["aid_frames"], frame, window):
                    continue  # 최근 보조기구 조건: 알림 시각 근처에 보조기구가 없으면 알리지 않는다
                alarms.append({"type": kind, "track": int(tid), "frame": int(frame), "end": int(end),
                               "alarm_frame": int(max(frame, confirm)), "box": track_box_at(tr, frame).tolist(),
                               **extra})
        for f in smoking_frames(tr, n_frames, rules):
            if rules["verify_threshold"] is not None and verify_score(tr, f) < rules["verify_threshold"]:
                continue  # 검증기가 흡연이 아니라고 본 후보
            box = track_box_at(tr, f)
            alarms.append({"type": "smoking", "track": int(tid), "frame": int(f), "end": int(f), "alarm_frame": int(f),
                           "box": None if box is None else box.tolist(), **extra})
    return sorted(alarms, key=lambda a: (a["frame"], a["type"]))


def verify_score(track: dict, frame: int) -> float:
    """흡연 후보의 검증 점수(msevents.verify.attach_verify_scores로 붙인 값). 없으면 검증을 빠뜨린 것이라 멈춘다."""
    try:
        return track["verify"][frame]
    except KeyError:
        raise KeyError(f"{frame}번 프레임 흡연 후보의 검증 점수가 없다 (후보 규칙 수치가 점수를 만들 때와 같은지 확인)") from None


def smoking_frames(track: dict, n_frames: int, rules: dict) -> list[int]:
    """트랙 하나의 흡연 후보 알림 프레임.

    rule: 손-입 신호(트랙이 보이는 프레임에만 값이 있음)를 클립 길이로 펼친 뒤 접근 횟수 규칙을 적용한다.
    learned: 학습형 판정기(H6)가 트랙 프레임마다 낸 점수(track["smoke_score"])가 기준값 이상이 된 프레임에 알린다.
             같은 흡연 장면의 중복 알림을 막는 방법은 규칙과 같다(알림 뒤 smoke_window 동안 다시 알리지 않음).
    """
    key = "hand_mouth" if rules["smoke_source"] == "rule" else "smoke_score"
    series = np.full(n_frames, np.nan)
    for f, v in zip(track["frames"], track[key]):
        if v is not None and 0 <= f < n_frames:
            series[f] = v
    if rules["smoke_source"] == "rule":
        return alarm_frames(series, rules["smoke_near"], rules["smoke_far"], rules["smoke_window"], rules["smoke_k"])
    return threshold_alarms(series, rules["smoke_threshold"], rules["smoke_window"])
