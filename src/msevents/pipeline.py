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
from msevents.mobility import aid_evidence, confirm_frame
from msevents.smoking import alarm_frames, hand_mouth_signal

DEFAULT_TRACKER = {"high": 0.5, "low": 0.1, "new_track": 0.6, "match_iou": 0.2, "max_lost": 10}
# 기본값은 사전 등록한 MVP 베이스라인(configs/rules/mvp.yaml)과 같다. 실험은 규칙 설정 파일로 값을 준다.
DEFAULT_RULES = {
    "min_aid_frames": 9,  # 교통약자 확정에 필요한 보조기구 연결 프레임 수 (dev에서 정함)
    "smoke_near": 0.5, "smoke_far": 0.75, "smoke_window": 120, "smoke_k": 4,  # 흡연 규칙 (dev에서 정함)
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


def process_clip(pose: dict, aids: dict | None, zones: list[np.ndarray], tracker: dict | None = None) -> dict:
    """한 클립의 추적·연결·신호·이벤트 후보를 계산한다.

    pose: 포즈 캐시 (frame, box, score, kpt, n_frames)
    aids: 보조기구 탐지 (frame, box, cls). 점수 기준은 이미 적용된 상태. None이면 보조기구 없음
    zones: 이 카메라의 출입구 구역 다각형 목록 (없으면 입장 판정 안 함)
    """
    n_frames = int(pose["n_frames"])
    ids = track_clip(pose["frame"], pose["box"], pose["score"], n_frames, **(tracker or DEFAULT_TRACKER))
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
    return {"n_frames": n_frames, "tracks": tracks}


def track_box_at(track: dict, frame: int) -> np.ndarray | None:
    """트랙의 특정 프레임 박스. 그 프레임에 없으면 None."""
    try:
        return np.asarray(track["boxes"][track["frames"].index(frame)], dtype=float)
    except ValueError:
        return None


def make_alarms(clip: dict, rules: dict | None = None) -> list[dict]:
    """process_clip 결과에 규칙 수치를 적용해 알림 목록을 만든다.

    알림 하나: {"type": entry|stop|smoking, "track", "frame": 이벤트 시각, "end", "alarm_frame": 알림을 낼 수 있는 시각,
               "box": 이벤트 시각의 트랙 박스}
    교통약자 알림은 이벤트 시각과 교통약자 확정 시각 중 늦은 쪽에 나간다(확정 전에는 알릴 수 없다).
    """
    rules = {**DEFAULT_RULES, **(rules or {})}
    n_frames = clip["n_frames"]
    alarms = []
    for tid, tr in clip["tracks"].items():
        confirm = confirm_frame(tr["aid_frames"], rules["min_aid_frames"])
        if confirm is not None:
            candidates = [("stop", s["frame"], s["end"]) for s in tr["stops"]]
            if tr["entry"] is not None:
                candidates.append(("entry", tr["entry"], tr["entry"]))
            for kind, frame, end in candidates:
                alarms.append({"type": kind, "track": int(tid), "frame": int(frame), "end": int(end),
                               "alarm_frame": int(max(frame, confirm)), "box": track_box_at(tr, frame).tolist()})
        # 흡연: 트랙이 보이는 프레임에만 값이 있는 신호를 클립 길이로 펼친 뒤 규칙을 적용한다
        series = np.full(n_frames, np.nan)
        for f, v in zip(tr["frames"], tr["hand_mouth"]):
            if v is not None and 0 <= f < n_frames:
                series[f] = v
        for f in alarm_frames(series, rules["smoke_near"], rules["smoke_far"], rules["smoke_window"], rules["smoke_k"]):
            box = track_box_at(tr, f)
            alarms.append({"type": "smoking", "track": int(tid), "frame": int(f), "end": int(f), "alarm_frame": int(f),
                           "box": None if box is None else box.tolist()})
    return sorted(alarms, key=lambda a: (a["frame"], a["type"]))
