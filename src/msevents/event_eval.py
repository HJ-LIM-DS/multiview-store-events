"""이벤트 단위 평가: 정답 이벤트 만들기, 시점 융합(묶기), 예측-정답 짝짓기, 지표, 세션 부트스트랩 신뢰구간.

정답 이벤트
- 교통약자(이동약자 클립): 정답 사람 1명의 박스에 예측과 같은 입장·정지 규칙(msevents.events)을 적용해 만든다.
- 흡연(흡연 클립): 라벨의 흡연 시작~끝 구간.

알림의 '누구' 확인 (status)
- gt: 알림을 낸 사람 박스가 그 시각의 정답 사람과 겹친다(교통약자: 박스 IoU >= 0.3, 흡연: 정답 머리 관절이 박스 안)
- other: 그 시각에 정답이 있는데 알림을 낸 사람은 다른 사람이다 (직원, 보호자 같은 일반인)
- unknown: 그 시각에 정답 라벨이 없어 누구인지 확인할 수 없다
  이동약자 프레임의 약 40%는 라벨이 없고, 그중 보이는데 라벨이 빠진 경우가 있어서 사전 등록대로 '무시'한다.
  다만 정답 이벤트 시각 근처라면 짝짓기에는 쓴다(라벨이 빠진 순간에도 이벤트는 일어날 수 있다).
- 흡연 클립의 교통약자 알림, 이동약자 클립의 흡연 알림은 정답 사람이 없으므로 모두 other다.

짝짓기 (같은 종류끼리, 시간 순서대로)
- 교통약자: 알림 시각이 정답 이벤트 시각 ±2초(6프레임) 안이면 맞힌 것. 시점 융합된 정답은 여러 시점의 시각을 가지며,
  그중 가장 이른 시각 - 2초 ~ 가장 늦은 시각 + 2초 범위를 쓴다.
- 흡연: 알림 시각이 [시작 - 2초, 끝] 안이면 맞힌 것.
- 이미 맞힌 정답에 또 걸린 알림은 '중복'으로 따로 센다(오경보도, 정답도 아님).
- 흡연 오경보는 '음성 시간'(이동약자 클립 전체 + 흡연 클립의 시작 2초 전까지) 안의 알림만 센다.
  흡연이 끝난 뒤의 알림은 담배를 든 채 손을 내리는 동작 등과 구분할 수 없어 세지 않는다.
"""

from __future__ import annotations

import json
import re

import numpy as np

from msevents.bytetrack import iou_matrix
from msevents.events import FPS, MATCH_TOL, entry_frame, stop_events
from msevents.mobility import confirm_frame
from msevents.pipeline import make_alarms, track_box_at
from msevents.track_eval import gt_person_boxes

MOBILITY_TYPES = ("entry", "stop")
KINDS = ("entry", "stop", "smoking")
HEAD_JOINTS = ("Center head", "Neck base")
SCOPES = {"view": "시점별", "single": "카메라 1대", "best_single": "가장 좋은 카메라 1대", "fused": "다중 시점 융합"}
SUMMARY_KEYS = ("n_gt", "tp", "fp", "fp_other", "dup", "ignored", "recall", "precision", "f1")


def gt_mobility_events(gt_boxes: dict[int, np.ndarray], zones: list[np.ndarray]) -> list[dict]:
    """정답 사람 1명의 {프레임: 박스}에 입장·정지 규칙을 적용한 정답 이벤트."""
    if not gt_boxes:
        return []
    frames = sorted(gt_boxes)
    boxes = np.stack([gt_boxes[f] for f in frames])
    events = [{"type": "stop", "frame": s["frame"], "end": s["end"]} for s in stop_events(frames, boxes)]
    entry = entry_frame(frames, boxes, zones)
    if entry is not None:
        events.append({"type": "entry", "frame": entry, "end": entry})
    return events


def gt_smoking_events(ann: dict) -> list[dict]:
    return [{"type": "smoking", "frame": e["start"], "end": e["end"]} for e in ann.get("smoking", [])]


def gt_head_points(ann: dict) -> dict[int, np.ndarray]:
    """흡연자 정답 관절에서 프레임별 머리 쪽 점(머리 중심, 없으면 목)을 뽑는다."""
    kp = ann.get("keypoints")
    if not kp:
        return {}
    idx = [kp["joints"].index(j) for j in HEAD_JOINTS]
    out = {}
    for f, row in zip(kp["frames"], kp["points"]):
        for i in idx:
            if row[i] is not None:
                out[int(f)] = np.asarray(row[i], dtype=float)
                break
    return out


def alarm_status(alarm: dict, scenario: str, gt_boxes: dict[int, np.ndarray], gt_heads: dict[int, np.ndarray],
                 iou_threshold: float = 0.3, head_expand: float = 0.1) -> str:
    """알림을 낸 사람이 정답 사람인지 확인한다: gt / other / unknown (모듈 설명 참고)."""
    is_mobility_alarm = alarm["type"] in MOBILITY_TYPES
    if is_mobility_alarm != (scenario == "mobility"):
        return "other"  # 이 클립에는 그 종류의 정답 사람이 없다
    box = alarm.get("box")
    if box is None:
        return "unknown"
    box = np.asarray(box, dtype=float)
    f = alarm["frame"]
    if is_mobility_alarm:
        if f not in gt_boxes:
            return "unknown"
        return "gt" if iou_matrix(box[None], gt_boxes[f][None])[0, 0] >= iou_threshold else "other"
    if f not in gt_heads:
        return "unknown"
    w, h = box[2] - box[0], box[3] - box[1]
    x, y = gt_heads[f]
    inside = (box[0] - head_expand * w <= x <= box[2] + head_expand * w
              and box[1] - head_expand * h <= y <= box[3] + head_expand * h)
    return "gt" if inside else "other"


def identity_key(event: dict):
    """같은 사람으로 볼 열쇠: 시점 간 전역 ID가 있으면 그것, 없으면 (시점, 트랙)이라 다른 알림과 묶이지 않는다."""
    if event.get("global_id") is not None:
        return ("global", event["global_id"])
    return ("track", event.get("view"), event.get("track"))


def cluster_events(events: list[dict], tol: int = MATCH_TOL, by_identity: bool = False) -> list[dict]:
    """같은 종류의 이벤트(여러 시점에서 나온 것)를 시간이 겹치면 하나로 묶는다. 융합의 핵심.

    두 이벤트의 [frame - tol, end + tol] 구간이 겹치면 같은 이벤트로 본다(겹침이 이어지면 모두 한 덩어리).
    by_identity=True(최종 시스템의 융합, preregistration.md 7.2)이면 같은 사람(identity_key)끼리만 묶는다.
    시각만으로 묶으면 같은 시각 다른 사람의 알림이 정답 인물의 알림에 묶여 가려지기 때문이다.
    묶음: {"type", "frame": 가장 이른 시각, "end": 가장 늦은 끝, "frames": 구성원 시각들, "members": 구성원}
    알림 묶음의 status는 구성원 중 하나라도 gt면 gt, 모두 other면 other, 나머지는 unknown이다.
    """
    groups: dict = {}
    for e in events:
        key = (e["type"], identity_key(e)) if by_identity else (e["type"],)
        groups.setdefault(key, []).append(e)
    clusters: list[dict] = []
    for key in sorted(groups, key=str):
        group: list[dict] = []
        for e in sorted(groups[key], key=lambda e: e["frame"]):
            last = group[-1] if group else None
            if last is not None and e["frame"] - tol <= last["end"] + tol:
                last["end"] = max(last["end"], e["end"])
                last["frames"].append(e["frame"])
                last["members"].append(e)
            else:
                group.append({"type": e["type"], "frame": e["frame"], "end": e["end"], "frames": [e["frame"]],
                              "members": [e]})
        clusters += group
    clusters.sort(key=lambda c: (c["type"], c["frame"]))
    for c in clusters:
        statuses = {m.get("status") for m in c["members"]}
        if statuses != {None}:
            c["status"] = "gt" if "gt" in statuses else ("other" if statuses == {"other"} else "unknown")
        c["alarm_frame"] = min(m.get("alarm_frame", m["frame"]) for m in c["members"])
    return clusters


def match_window(gt: dict, tol: int = MATCH_TOL) -> tuple[int, int]:
    if gt["type"] == "smoking":
        return gt["frame"] - tol, gt["end"]
    return min(gt["frames"]) - tol, max(gt["frames"]) + tol


def match_unit(gt_clusters: list[dict], alarm_clusters: list[dict], negative: tuple[int, int] | None,
               tol: int = MATCH_TOL) -> dict:
    """평가 단위 하나(시점 하나 또는 세션 하나)의 정답 묶음과 알림 묶음을 짝지어 종류별 개수를 센다.

    negative: 흡연 오경보를 세는 음성 시간 [시작, 끝) 프레임. None이면 흡연 오경보를 세지 않는다.
    반환: {종류: {"n_gt", "tp", "fp", "fp_other", "dup", "ignored", "latency": [..]}}
    """
    out = {}
    for kind in ("entry", "stop", "smoking"):
        gts = [g for g in gt_clusters if g["type"] == kind]
        alarms = sorted((a for a in alarm_clusters if a["type"] == kind), key=lambda a: a["frame"])
        windows = [match_window(g, tol) for g in gts]
        matched = [False] * len(gts)
        counts = {"n_gt": len(gts), "tp": 0, "fp": 0, "fp_other": 0, "dup": 0, "ignored": 0, "latency": []}
        for a in alarms:
            status = a.get("status", "unknown")
            # 묶음 안에 다른 사람(other)의 알림이 섞여 있어도 묶음 시각이 그쪽으로 당겨지지 않게,
            # 정답 사람일 수 있는 구성원(gt, unknown)의 시각들로 정답 구간에 드는지 본다.
            members = [m for m in a.get("members", [a]) if m.get("status", "unknown") != "other"] or [a]
            hits = [i for i, (lo, hi) in enumerate(windows) if any(lo <= m["frame"] <= hi for m in members)]
            if status != "other" and hits:
                free = [i for i in hits if not matched[i]]
                if free:
                    matched[free[0]] = True
                    counts["tp"] += 1
                    first_alarm = min(m.get("alarm_frame", m["frame"]) for m in members)
                    counts["latency"].append(first_alarm - gts[free[0]]["frame"])
                else:
                    counts["dup"] += 1
                continue
            if kind == "smoking":
                in_negative = negative is not None and negative[0] <= a["frame"] < negative[1]
                if in_negative or (hits and status == "other"):
                    counts["fp"] += 1
                    counts["fp_other"] += int(status == "other")
                else:
                    counts["ignored"] += 1
            elif status == "unknown":
                counts["ignored"] += 1
            else:
                counts["fp"] += 1
                counts["fp_other"] += int(status == "other")
        counts["matched"] = matched  # 정답 묶음별로 찾았는지 (McNemar 짝 비교용, 정답 묶음 순서와 같다)
        out[kind] = counts
    return out


def mcnemar(units_a: list[dict], units_b: list[dict], kinds: tuple[str, ...]) -> dict:
    """같은 정답 이벤트에 대해 시스템 A와 B가 찾았는지를 짝지어 비교하는 McNemar 정확 검정.

    두 단위 목록은 같은 세션 순서이고 같은 정답 묶음을 써야 한다(evaluate_clips의 fused와 best_single).
    b = A만 찾은 이벤트 수, c = B만 찾은 이벤트 수. 둘 다 찾았거나 둘 다 놓친 이벤트는 차이에 정보가 없어 빠진다.
    귀무가설(두 시스템이 같다)에서는 b와 c가 반반이어야 하므로, 이항 검정으로 p값을 계산한다.
    """
    from scipy.stats import binomtest

    b = c = 0
    for ua, ub in zip(units_a, units_b):
        for kind in kinds:
            for fa, fb in zip(ua[kind]["matched"], ub[kind]["matched"]):
                b += int(fa and not fb)
                c += int(fb and not fa)
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only": b, "b_only": c, "p_value": float(p)}


def summarize(units: list[dict], kind: str) -> dict:
    """평가 단위들의 개수를 더해 재현율·정밀도·F1을 계산한다."""
    tot = {k: sum(u[kind][k] for u in units) for k in ("n_gt", "tp", "fp", "fp_other", "dup", "ignored")}
    recall = tot["tp"] / tot["n_gt"] if tot["n_gt"] else float("nan")
    precision = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    latency = alarm_latency(units, kind)
    negative_hours = sum(u.get("negative_frames", 0) for u in units) / FPS / 3600
    return {**tot, "recall": recall, "precision": precision, "f1": f1,
            "latency_median_s": float(np.median(latency)) / FPS if latency else float("nan"),
            "negative_hours": negative_hours,
            "fp_per_hour": tot["fp"] / negative_hours if negative_hours > 0 else float("nan")}


def bootstrap_ci(units: list[dict], groups: list[str], kind: str, metric: str, n_boot: int = 2000,
                 seed: int = 0) -> tuple[float, float]:
    """세션 단위 부트스트랩 95% 신뢰구간. 같은 세션의 단위(시점들)는 함께 뽑힌다."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[dict]] = {}
    for u, g in zip(units, groups):
        by_group.setdefault(g, []).append(u)
    keys = sorted(by_group)
    values = []
    for _ in range(n_boot):
        sample = [u for k in rng.choice(keys, size=len(keys), replace=True) for u in by_group[k]]
        v = summarize(sample, kind)[metric]
        if not np.isnan(v):
            values.append(v)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def bootstrap_diff_ci(units_a: list[dict], units_b: list[dict], groups: list[str], kind: str, metric: str,
                      n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """같은 평가 단위로 잰 두 시스템(A, B)의 지표 차이(A - B)와 세션 부트스트랩 95% 신뢰구간 (차이, 아래, 위).

    두 단위 목록은 같은 순서(같은 세션·시점)여야 한다. 한 번 뽑은 세션을 두 시스템에 똑같이 쓰는 짝 부트스트랩이라,
    세션마다 난이도가 다른 데서 오는 흔들림이 차이에서 빠진다(H5 검증 전후 비교).
    """
    assert len(units_a) == len(units_b) == len(groups)
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    keys = sorted(by_group)
    diff = summarize(units_a, kind)[metric] - summarize(units_b, kind)[metric]
    values = []
    for _ in range(n_boot):
        idx = [i for k in rng.choice(keys, size=len(keys), replace=True) for i in by_group[k]]
        v = summarize([units_a[i] for i in idx], kind)[metric] - summarize([units_b[i] for i in idx], kind)[metric]
        if not np.isnan(v):
            values.append(v)
    if not values:
        return float(diff), float("nan"), float("nan")
    return float(diff), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def require_view_agreement(alarms: list[dict], kind: str, min_views: int, tol: int = MATCH_TOL) -> list[dict]:
    """kind 알림 가운데, 자기 시각 ±tol 프레임 안에 자기를 포함해 min_views개 이상 시점의 같은 종류 알림이 있는 것만 남긴다.

    다른 종류의 알림은 그대로 둔다. 시점 하나의 오경보(손을 얼굴에 대는 동작 등)는 다른 시점에서 함께 나오기 어렵다는
    가정의 단순 규칙이다.
    """
    of_kind = [a for a in alarms if a["type"] == kind]
    kept = []
    for a in alarms:
        if a["type"] != kind:
            kept.append(a)
            continue
        views = {b["view"] for b in of_kind if abs(b["frame"] - a["frame"]) <= tol}
        if len(views) >= min_views:
            kept.append(a)
    return kept


def _negative(gt_clusters: list[dict], n_frames: int, tol: int = MATCH_TOL) -> tuple[int, int]:
    """흡연 오경보를 세는 음성 시간: 흡연 정답이 없으면 전체, 있으면 가장 이른 시작 2초 전까지."""
    starts = [g["frame"] for g in gt_clusters if g["type"] == "smoking"]
    return (0, n_frames) if not starts else (0, max(0, min(starts) - tol))


def evaluate_clips(items: list[dict], rules: dict) -> dict:
    """클립별 파이프라인 결과에 규칙을 적용하고 세 가지 단위로 평가한다.

    items: [{"pred": process_clip 결과(+clip_id, scenario, session, camera), "ann": 라벨, "zones": 구역}]
    반환 (각 단위 목록과 같은 순서의 세션 키 목록)
    - view:   시점 하나 = 단위 하나, 그 시점의 정답과 비교 (알고리즘 자체의 성능)
    - single: (세션, 시점) = 단위 하나, 세션 전체 정답과 비교 (카메라 한 대만 있을 때)
    - fused:  세션 하나 = 단위 하나, 모든 시점 알림을 융합해 세션 정답과 비교
    - best_single: 세션마다 그 세션의 정답 이벤트를 가장 많이 담은 카메라 한 대(동률이면 카메라 코드 순 첫째)
              정답을 보고 고른 '가장 좋은 자리의 카메라'라서 단일 카메라에 유리한 비교다. 융합과 McNemar로 짝 비교한다.
    - gate:   교통약자로 확정된 트랙의 누구 확인 결과 개수 (other = 일반인 확정)

    rules의 평가 관련 항목 (msevents.pipeline.DEFAULT_RULES 참고)
    - fusion: "time"이면 시각만으로, "identity"이면 같은 전역 ID끼리만 알림을 묶는다(모든 단위에 같이 적용).
    - smoke_min_views: 2이면 융합 단위에서 흡연 알림은 ±2초 안에 다른 시점의 흡연 알림이 있을 때만 남긴다.
      카메라가 1대인 세션은 그대로 둔다. VLM 검증(H5)과 비교하는 단순 대조군이다(preregistration.md 7.4).
    """
    by_identity = rules.get("fusion", "time") == "identity"
    min_views = int(rules.get("smoke_min_views", 1))
    view_units, view_groups = [], []
    sessions: dict[str, list[dict]] = {}
    gate = {"gt": 0, "other": 0, "unknown": 0}
    for item in items:
        pred, ann = item["pred"], item["ann"]
        scenario, n_frames = pred["scenario"], pred["n_frames"]
        gt_boxes = gt_person_boxes(ann["people"]) if scenario == "mobility" else {}
        gt_heads = gt_head_points(ann) if scenario == "smoking" else {}
        gt_events = gt_mobility_events(gt_boxes, item["zones"]) + gt_smoking_events(ann)
        alarms = make_alarms(pred, rules)
        for a in alarms:
            a["status"] = alarm_status(a, scenario, gt_boxes, gt_heads)
            a["view"] = pred["camera"]
        gt_clusters = cluster_events(gt_events)
        negative = _negative(gt_clusters, n_frames)
        unit = match_unit(gt_clusters, cluster_events(alarms, by_identity=by_identity), negative)
        unit["negative_frames"] = negative[1] - negative[0]
        view_units.append(unit)
        view_groups.append(pred["session"])
        sessions.setdefault(pred["session"], []).append(
            {"camera": pred["camera"], "gt": gt_events, "alarms": alarms, "n_frames": n_frames})

        for tr in pred["tracks"].values():  # 게이트 확인: 확정된 트랙이 정답 교통약자인가
            c = confirm_frame(tr["aid_frames"], rules["min_aid_frames"])
            if c is None:
                continue
            f = c if c >= 0 else tr["frames"][0]
            probe = {"type": "stop", "frame": f, "box": track_box_at(tr, f).tolist()}
            gate[alarm_status(probe, scenario, gt_boxes, gt_heads)] += 1

    fused_units, fused_groups, single_units, single_groups, best_units = [], [], [], [], []
    for session, views in sessions.items():
        gt_clusters = cluster_events([e for v in views for e in v["gt"]])
        negative = _negative(gt_clusters, max(v["n_frames"] for v in views))
        session_alarms = [a for v in views for a in v["alarms"]]
        if min_views > 1 and len(views) > 1:
            session_alarms = require_view_agreement(session_alarms, "smoking", min_views)
        fused = match_unit(gt_clusters, cluster_events(session_alarms, by_identity=by_identity), negative)
        fused["negative_frames"] = negative[1] - negative[0]
        fused_units.append(fused)
        fused_groups.append(session)
        best = min(views, key=lambda v: (-len(v["gt"]), v["camera"]))
        for v in views:
            single = match_unit(gt_clusters, cluster_events(v["alarms"], by_identity=by_identity), negative)
            single["negative_frames"] = negative[1] - negative[0]
            single_units.append(single)
            single_groups.append(session)
            if v is best:
                best_units.append(single)
    return {"view": (view_units, view_groups), "single": (single_units, single_groups),
            "fused": (fused_units, fused_groups), "best_single": (best_units, fused_groups), "gate": gate}


def make_report(result: dict, n_boot: int = 2000) -> dict:
    """네 단위 x 세 종류의 지표·신뢰구간 표와, 융합 대 가장 좋은 카메라 1대 McNemar 검정을 만든다.

    result는 evaluate_clips의 반환값이거나, 저장해 둔 개수 기록을 result_from_record로 되돌린 것이다.
    개수만으로 계산하므로 두 경우의 결과가 같다(CI에서 이것을 검사한다).
    """
    rows = []
    for scope in SCOPES:
        units, groups = result[scope]
        for kind in KINDS:
            s = summarize(units, kind)
            row = {"scope": scope, "type": kind, **{k: s[k] for k in SUMMARY_KEYS}}
            row["recall_ci"] = bootstrap_ci(units, groups, kind, "recall", n_boot)
            if kind == "smoking":
                row["fp_per_hour"] = s["fp_per_hour"]
                row["fp_per_hour_ci"] = bootstrap_ci(units, groups, kind, "fp_per_hour", n_boot)
                row["latency_median_s"] = s["latency_median_s"]
            else:
                row["f1_ci"] = bootstrap_ci(units, groups, kind, "f1", n_boot)
            rows.append(row)
    # 융합 대 가장 좋은 카메라 1대: 같은 정답 이벤트를 찾았는지 짝지어 비교 (H3: 교통약자, H4: 흡연)
    tests = {name: mcnemar(result["fused"][0], result["best_single"][0], kinds)
             for name, kinds in {"mobility(entry+stop)": MOBILITY_TYPES, "smoking": ("smoking",)}.items()}
    return {"rows": rows, "gate": result["gate"], "mcnemar_fused_vs_best_single": tests, "n_boot": n_boot}


def counts_record(result: dict) -> dict:
    """평가 결과에서 평가 단위(시점·세션)별 개수만 뽑아 저장할 형태로 만든다.

    단위마다 종류별 정답 수, 맞힘·오경보·중복·무시 수, 맞힌 알림의 지연(프레임), 정답 묶음별 맞힘 여부와
    흡연 음성 시간(프레임)만 남는다. 박스, 관절, 라벨 원자료는 들어가지 않으므로 저장소에 올릴 수 있다.
    그룹(세션 이름)은 세션 부트스트랩에서 같은 세션의 단위를 함께 뽑는 데 쓴다.
    """
    return {"scopes": {s: {"groups": list(result[s][1]), "units": result[s][0]} for s in SCOPES},
            "gate": result["gate"]}


def dumps_report(out: dict) -> str:
    """평가 결과를 JSON 문자열로 만든다. 요약은 들여써서 읽기 쉽게, 평가 단위는 하나를 한 줄로 쓴다.

    단위별 개수까지 들여쓰면 목록의 값마다 줄이 생겨 파일이 3배 커지고, 저장소의 diff도 읽기 어렵다.
    """
    units: list[str] = []

    def plain(value):  # numpy 정수·실수를 파이썬 값으로 (JSON이 numpy 형식을 모른다)
        return value.item() if hasattr(value, "item") else float(value)

    def mark(unit: dict) -> str:
        units.append(json.dumps(unit, ensure_ascii=False, separators=(",", ":"), default=plain))
        return f"@@unit{len(units) - 1}@@"

    marked = {**out}
    if "counts" in out:
        marked["counts"] = {**out["counts"], "scopes": {
            s: {"groups": v["groups"], "units": [mark(u) for u in v["units"]]}
            for s, v in out["counts"]["scopes"].items()}}
    text = json.dumps(marked, indent=1, ensure_ascii=False, default=plain)
    return re.sub(r'"@@unit(\d+)@@"', lambda m: units[int(m.group(1))], text) + "\n"


def result_from_record(record: dict) -> dict:
    """counts_record로 저장한 기록을 make_report가 받는 형태로 되돌린다."""
    return {**{s: (record["scopes"][s]["units"], record["scopes"][s]["groups"]) for s in SCOPES},
            "gate": record["gate"]}


def alarm_latency(units: list[dict], kind: str) -> list[int]:
    """맞힌 알림의 '이벤트 시각 -> 실제 알림 시각' 지연(프레임) 목록. 짝짓기는 이벤트 시각으로 하므로 따로 본다."""
    return [x for u in units for x in u[kind]["latency"]]
