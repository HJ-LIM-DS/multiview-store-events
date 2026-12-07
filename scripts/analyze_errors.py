"""최종 시스템의 오류 분석 (사후 분석). 시스템은 바꾸지 않고, 저장된 예측으로 놓침과 오경보의 원인을 나눈다.

모든 분석은 시점별(카메라 한 대 = 평가 단위 하나, 그 시점의 정답) 기준이다. 알고리즘이 어디서 끊기는지 보기 위해서다.

1. 교통약자 놓침: 놓친 정답 이벤트마다 파이프라인의 어느 단계에서 끊겼는지 앞에서부터 따진다.
   - no_track      : 정답 이벤트 시각 ±2초 안에 정답 인물과 겹치는(IoU >= 0.3) 예측 트랙이 없다 (사람 탐지·추적 단계)
   - timing        : 겹치는 트랙에 같은 종류 후보는 있지만 모두 ±2초 밖이다 (트랙 시작이 늦거나 정지 구간 시작이 다름)
   - no_candidate  : 겹치는 트랙에 같은 종류 후보가 아예 없다 (입장·정지 규칙을 예측 박스가 만족하지 못함)
   - not_confirmed : ±2초 안 후보가 있지만 그 트랙이 교통약자로 확정되지 않았다 (보조기구 연결 프레임 < 게이트)
   - recent_aid    : 확정은 됐지만 최근 보조기구 조건으로 막혔다
   - other         : 위 단계는 다 지났는데 짝이 안 됐다 (알림 박스가 그 시각 정답과 안 겹치는 등)
2. 정답 인물의 교통약자 오경보: 정답 인물이 냈는데 정답 이벤트와 짝이 안 된 알림을, 같은 종류 정답 이벤트와의
   시각 차이와 그 사람을 앞서 잡은 다른 트랙이 있었는지(추적 끊김)로 나눈다.
3. 보조기구 종류별(휠체어, 지팡이): 정답 보조기구 박스를 탐지기가 찾은 비율(IoU >= 0.5, 클래스 무관),
   정답 인물에 보조기구가 실제로 연결된 프레임 비율, 정답 인물이 확정된 시점 비율, 시점별 재현율을 기준선과 비교한다.
4. 흡연 놓침·오경보: 흡연자 머리를 담은 트랙이 있었는지, 학습형 점수가 기준값에 닿았는지로 나눈다.
5. 규칙 사다리: 게이트와 최근 보조기구 조건을 하나씩 풀어 재현율과 일반인 알림이 어떻게 바뀌는지 본다.
   기준선 예측에도 최종 규칙을 하나씩 얹어, 기준선의 일반인 알림을 어느 쪽이 없앴는지 본다.

실행: uv run python scripts/analyze_errors.py --pred test_final --rules configs/rules/final.yaml \
        --aids aid_p2strip_s960 --base-pred test_base --base-rules configs/rules/mvp.yaml --base-aids aid_base_s960
출력: WORK_DIR/eval/errors_<pred>_*.csv (이벤트·알림·클립별 상세. 프레임 번호가 있어 저장소에 올리지 않는다)
      results/errors_<pred>.json (개수만)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from eval_events import load_items
from run_pipeline import model_aids

from msevents.bytetrack import iou_matrix
from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import (
    MOBILITY_TYPES,
    _negative,
    alarm_status,
    cluster_events,
    evaluate_clips,
    gt_head_points,
    gt_mobility_events,
    gt_smoking_events,
    match_unit,
    match_window,
    summarize,
)
from msevents.events import ENTRY_START_MARGIN, MATCH_TOL, STOP_MIN_OBS, STOP_MOVE_RATIO, STOP_WINDOW
from msevents.mobility import AID_CLASSES, aid_near, confirm_frame
from msevents.pipeline import load_rules, make_alarms, smoking_frames
from msevents.track_eval import gt_person_boxes

PERSON_IOU = 0.3  # 알림의 '누구' 확인과 같은 기준
AID_IOU = 0.5  # 보조기구 탐지 성공 기준 (AP50과 같은 기준)
MISS_CAUSES = ("no_track", "timing", "no_candidate", "not_confirmed", "recent_aid", "other")
SMOKE_CAUSES = ("no_head_label", "no_track", "below_threshold", "suppressed", "other")


def iou(a, b) -> float:
    return float(iou_matrix(np.asarray(a, dtype=float)[None], np.asarray(b, dtype=float)[None])[0, 0])


def alarm_outcomes(gt_clusters: list[dict], alarm_clusters: list[dict], negative, kind: str) -> tuple[list, list]:
    """match_unit과 같은 규칙·순서로 알림 묶음마다 결과(tp, dup, fp, ignored)를 매긴다.

    match_unit은 개수만 돌려주므로, 어떤 알림이 오경보였는지 보려고 같은 과정을 한 번 더 밟는다.
    반환: ([(알림 묶음, 결과)], 정답 묶음별 맞힘 여부). 맞힘 여부는 match_unit 결과와 같은지 호출하는 쪽에서 확인한다.
    """
    gts = [g for g in gt_clusters if g["type"] == kind]
    windows = [match_window(g) for g in gts]
    matched = [False] * len(gts)
    out = []
    for a in sorted((a for a in alarm_clusters if a["type"] == kind), key=lambda a: a["frame"]):
        status = a.get("status", "unknown")
        members = [m for m in a.get("members", [a]) if m.get("status", "unknown") != "other"] or [a]
        hits = [i for i, (lo, hi) in enumerate(windows) if any(lo <= m["frame"] <= hi for m in members)]
        if status != "other" and hits:
            free = [i for i in hits if not matched[i]]
            if free:
                matched[free[0]] = True
            out.append((a, "tp" if free else "dup"))
            continue
        if kind == "smoking":
            in_negative = negative is not None and negative[0] <= a["frame"] < negative[1]
            out.append((a, "fp" if in_negative or (hits and status == "other") else "ignored"))
        else:
            out.append((a, "ignored" if status == "unknown" else "fp"))
    return out, matched


def view_results(items: list[dict], rules: dict) -> list[dict]:
    """evaluate_clips의 시점별 단위와 같은 계산을 하되, 정답 묶음·알림 묶음·맞힘 여부를 함께 남긴다."""
    by_identity = rules.get("fusion", "time") == "identity"
    views = []
    for item in items:
        pred, ann = item["pred"], item["ann"]
        scenario = pred["scenario"]
        gt_boxes = gt_person_boxes(ann["people"]) if scenario == "mobility" else {}
        gt_heads = gt_head_points(ann) if scenario == "smoking" else {}
        gt_clusters = cluster_events(gt_mobility_events(gt_boxes, item["zones"]) + gt_smoking_events(ann))
        alarms = make_alarms(pred, rules)
        for a in alarms:
            a["status"] = alarm_status(a, scenario, gt_boxes, gt_heads)
            a["view"] = pred["camera"]
        alarm_clusters = cluster_events(alarms, by_identity=by_identity)
        negative = _negative(gt_clusters, pred["n_frames"])
        unit = match_unit(gt_clusters, alarm_clusters, negative)
        outcomes, matched = {}, {}
        for kind in ("entry", "stop", "smoking"):
            outcomes[kind], matched[kind] = alarm_outcomes(gt_clusters, alarm_clusters, negative, kind)
            assert matched[kind] == unit[kind]["matched"], "알림 결과 재계산이 match_unit과 다르다"
        views.append({"item": item, "gt_boxes": gt_boxes, "gt_heads": gt_heads, "gt_clusters": gt_clusters,
                      "outcomes": outcomes, "matched": matched, "unit": unit})
    return views


def overlap_frames(track: dict, gt_boxes: dict, lo: int = -10**9, hi: int = 10**9) -> list[int]:
    """[lo, hi] 프레임 가운데 트랙 박스가 정답 인물 박스와 IoU >= 0.3으로 겹치는 프레임."""
    return [f for f, b in zip(track["frames"], track["boxes"])
            if lo <= f <= hi and f in gt_boxes and iou(b, gt_boxes[f]) >= PERSON_IOU]


def candidates(track: dict, kind: str) -> list[int]:
    """트랙의 같은 종류 이벤트 후보 시각 (확정·최근 보조기구 조건을 적용하기 전)."""
    if kind == "entry":
        return [] if track["entry"] is None else [int(track["entry"])]
    return [int(s["frame"]) for s in track["stops"]]


def aid_boxes_by_frame(frames, boxes, classes) -> dict[int, list]:
    """{프레임: [(박스, 클래스 번호), ...]}"""
    out: dict[int, list] = {}
    for f, b, c in zip(frames, boxes, classes):
        out.setdefault(int(f), []).append((np.asarray(b, dtype=float), int(c)))
    return out


def gt_aid_boxes(ann: dict) -> dict[int, list]:
    frames, boxes, classes = [], [], []
    for aid in ann["aids"]:
        frames += aid["frames"]
        boxes += aid["boxes"]
        classes += [AID_CLASSES.index(aid["label"])] * len(aid["frames"])
    return aid_boxes_by_frame(frames, boxes, classes)


def detected(gt_box, det: dict[int, list], frame: int, cls: int | None = None) -> bool:
    """정답 보조기구 박스를 탐지기가 찾았는가 (IoU >= 0.5). cls를 주면 클래스도 맞아야 한다."""
    return any(iou(gt_box, b) >= AID_IOU and (cls is None or c == cls) for b, c in det.get(frame, []))


def classify_miss(g: dict, pred: dict, gt_boxes: dict, rules: dict, gt_aids: dict, det: dict) -> dict:
    """놓친 교통약자 정답 묶음 하나가 어느 단계에서 끊겼는지 (모듈 설명의 1번 분류)."""
    kind = g["type"]
    lo, hi = match_window(g)
    tracks = pred["tracks"]
    near = {tid: overlap_frames(tr, gt_boxes, lo, hi) for tid, tr in tracks.items()}
    near = {tid: fs for tid, fs in near.items() if fs}
    row = {"cause": "", "n_tracks": len(near), "cand_offset": None, "first_overlap_offset": None,
           "aid_frames": None, "gt_aid_on_track": None, "det_on_track": None}
    if not near:
        first = [f for tr in tracks.values() for f in overlap_frames(tr, gt_boxes)]
        row["first_overlap_offset"] = (min(first) - g["frame"]) if first else None
        row["cause"] = "no_track"
        return row
    cands = [(tid, c) for tid in near for c in candidates(tracks[tid], kind)]
    in_win = [(tid, c) for tid, c in cands if lo <= c <= hi]
    if not in_win:
        starts = [tracks[tid]["frames"][0] - g["frame"] for tid in near]
        row["first_overlap_offset"] = min(starts, key=abs)  # 겹치는 트랙의 시작 시각 차이 (입장 후보는 트랙 시작이다)
        if cands:
            row["cand_offset"] = min((c - g["frame"] for _, c in cands), key=abs)
            row["cause"] = "timing"
            row["sub"] = "early" if row["cand_offset"] < 0 else "late"
        else:
            row["cause"] = "no_candidate"
            if kind == "entry":
                # 입장 후보가 없는 이유: 트랙이 클립 시작 직후(2프레임 이하)부터 보였거나, 처음 박스들이 출입구 구역 밖
                start = g["frame"] + row["first_overlap_offset"]
                row["sub"] = "clip_start" if start <= ENTRY_START_MARGIN else "outside_zone"
            else:
                tid = max(near, key=lambda t: len(near[t]))
                tr = tracks[tid]
                obs, move = stop_measure(tr["frames"], tr["boxes"], lo, hi)
                row.update(stop_obs=obs, stop_move=move, sub=stop_sub(obs, move))
        return row
    order = {"not_confirmed": 0, "recent_aid": 1, "other": 2}
    best, best_tid = None, None
    for tid, c in in_win:
        tr = tracks[tid]
        if confirm_frame(tr["aid_frames"], rules["min_aid_frames"]) is None:
            stage = "not_confirmed"
        elif rules["recent_aid_window"] and not aid_near(tr["aid_frames"], c, rules["recent_aid_window"]):
            stage = "recent_aid"
        else:
            stage = "other"
        if best is None or order[stage] > order[best]:
            best, best_tid = stage, tid
    tr = tracks[best_tid]
    on_track = [f for f in tr["frames"] if f in gt_aids]  # 이 트랙이 보이는 동안 정답 보조기구 박스가 있는 프레임
    row.update(cause=best, aid_frames=len(tr["aid_frames"]), gt_aid_on_track=len(on_track), track_len=len(tr["frames"]),
               det_on_track=sum(any(detected(b, det, f) for b, _ in gt_aids[f]) for f in on_track))
    if best == "not_confirmed":
        # 트랙 자체가 게이트보다 짧은 조각이면 보조기구가 매 프레임 붙어도 확정될 수 없다
        row["sub"] = "short_track" if len(tr["frames"]) < rules["min_aid_frames"] else "few_links"
    return row


def stop_measure(frames, boxes, lo: int, hi: int) -> tuple[int, float]:
    """정지 판정 창(5초)을 [lo, hi]의 각 끝 시각 t에 대 보고, 가장 많이 관측된 수와 가장 작은 이동 비율을 돌려준다.

    이동 비율 = 창 안 박스 중심 사이 가장 먼 거리 / 박스 높이 중앙값 (msevents.events.still_frames와 같은 계산).
    관측이 STOP_MIN_OBS 이상인 창이 없으면 이동 비율은 nan이다.
    """
    frames = np.asarray(frames, dtype=int)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    best_obs, best_move = 0, np.nan
    for t in frames[(frames >= lo) & (frames <= hi)]:  # still_frames처럼 관측된 프레임에서만 본다
        m = (frames > t - STOP_WINDOW) & (frames <= t)
        best_obs = max(best_obs, int(m.sum()))
        if m.sum() >= STOP_MIN_OBS:
            c = centers[m]
            move = np.linalg.norm(c[:, None] - c[None], axis=2).max() / np.median(boxes[m, 3] - boxes[m, 1])
            best_move = move if np.isnan(best_move) else min(best_move, move)
    return best_obs, float(best_move)


def stop_sub(obs: int, move: float) -> str:
    """정지 판정이 갈린 이유: 5초 창 관측 부족(obs_short), 이동량이 기준 이상(moved), 그 밖(still_elsewhere)."""
    if obs < STOP_MIN_OBS:
        return "obs_short"
    return "moved" if move >= STOP_MOVE_RATIO else "still_elsewhere"


def classify_fp(a: dict, gt_clusters: list[dict], pred: dict, gt_boxes: dict) -> dict:
    """정답 인물이 냈지만 정답 이벤트와 짝이 안 된 교통약자 알림 하나 (모듈 설명의 2번 분류)."""
    kind = a["type"]
    same = [g for g in gt_clusters if g["type"] == kind]
    offset = min((a["frame"] - g["frame"] for g in same), key=abs) if same else None
    tids = {m["track"] for m in a["members"] if m.get("status") == "gt"} or {m["track"] for m in a["members"]}
    tid = min(tids)
    start = pred["tracks"][str(tid)]["frames"][0]
    before = [f for t, tr in pred["tracks"].items() if int(t) != tid for f in overlap_frames(tr, gt_boxes, hi=start - 1)]
    gt_start = min(gt_boxes) if gt_boxes else None
    if kind == "entry":
        if before:
            cause = "fragment"  # 같은 사람을 앞서 잡은 다른 트랙이 있었다: 추적이 끊겨 새 트랙이 출입구 근처에서 시작
        elif gt_start is not None and gt_start < start - MATCH_TOL:
            cause = "late_detect"  # 정답 라벨은 더 일찍 시작했는데 처음 잡힌 것이 늦었다
        else:
            cause = "other"
    else:
        cause = "gt_no_stop" if offset is None else "stop_offset"
    row = {"cause": cause, "gt_offset": offset, "track_start_minus_gt_start": None if gt_start is None else start - gt_start,
           "prev_track_overlap": bool(before)}
    if kind == "stop" and gt_boxes:
        # 정답 박스로 같은 시각의 정지 창을 재 보면: 라벨 관측이 모자란가(obs_short), 정답 박스는 움직였나(moved)
        frames = sorted(gt_boxes)
        obs, move = stop_measure(frames, np.stack([gt_boxes[f] for f in frames]),
                                 a["frame"] - MATCH_TOL, a["frame"] + MATCH_TOL)
        row.update(gt_stop_obs=obs, gt_stop_move=move, sub=None if cause == "stop_offset" else "gt_" + stop_sub(obs, move))
    return row


def classify_smoke_miss(g: dict, pred: dict, gt_heads: dict, rules: dict) -> dict:
    """놓친 흡연 정답 묶음 하나 (모듈 설명의 4번 분류)."""
    lo, hi = match_window(g)
    row = {"cause": "", "n_tracks": 0, "max_score": None}
    if not any(lo <= f <= hi for f in gt_heads):
        row["cause"] = "no_head_label"
        return row
    best, crossed, alarmed_in_win, early_alarm = -np.inf, False, False, False
    for tr in pred["tracks"].values():
        scores = tr.get("smoke_score") or [None] * len(tr["frames"])
        holds = any(lo <= f <= hi and alarm_status({"type": "smoking", "frame": f, "box": b}, "smoking", {}, gt_heads)
                    == "gt" for f, b in zip(tr["frames"], tr["boxes"]))
        if not holds:
            continue  # 이 구간에 흡연자 머리를 담은 적이 없는 트랙
        row["n_tracks"] += 1
        in_win = [s for f, s in zip(tr["frames"], scores) if lo <= f <= hi and s is not None]
        if in_win:
            best = max(best, max(in_win))
        first_cross = next((f for f, s in zip(tr["frames"], scores)
                            if lo <= f <= hi and s is not None and s >= rules["smoke_threshold"]), None)
        if first_cross is None:
            continue
        crossed = True
        alarms = smoking_frames(tr, pred["n_frames"], rules)  # 실제 알림 시각 (중복 방지 적용 뒤)
        alarmed_in_win |= any(lo <= a <= hi for a in alarms)
        early_alarm |= any(a < lo and first_cross - a < rules["smoke_window"] for a in alarms)
    row["max_score"] = None if best == -np.inf else float(best)
    if row["n_tracks"] == 0:
        row["cause"] = "no_track"
    elif not crossed:
        row["cause"] = "below_threshold"
    elif not alarmed_in_win and early_alarm:
        row["cause"] = "suppressed"  # 같은 트랙의 앞선 알림(40초 안)이 중복 방지로 이 구간의 알림을 막았다
    else:
        row["cause"] = "other"
    return row


def mobility_analysis(views: list[dict], base_views: list[dict], rules: dict, aids_dir, paths) -> tuple:
    miss_rows, fp_rows, clip_rows = [], [], []
    for v, bv in zip(views, base_views):
        pred, ann = v["item"]["pred"], v["item"]["ann"]
        if pred["scenario"] != "mobility":
            continue
        assert pred["clip_id"] == bv["item"]["pred"]["clip_id"]
        aid_type = "+".join(sorted({a["label"] for a in ann["aids"]})) or "none"
        gt_aids = gt_aid_boxes(ann)
        det = {}
        for name, d in aids_dir.items():
            cache = model_aids(paths.work_dir / "aid" / d / f"{pred['clip_id']}.npz", 0.25)
            det[name] = aid_boxes_by_frame(cache["frame"], cache["box"], cache["cls"])
        base_info = {"clip_id": pred["clip_id"], "session": pred["session"], "camera": pred["camera"],
                     "aid_type": aid_type}
        for kind in MOBILITY_TYPES:
            gts = [g for g in v["gt_clusters"] if g["type"] == kind]
            for i, g in enumerate(gts):
                row = {**base_info, "type": kind, "gt_frame": g["frame"], "found": v["matched"][kind][i],
                       "found_base": bv["matched"][kind][i]}
                if not row["found"]:
                    row.update(classify_miss(g, pred, v["gt_boxes"], rules, gt_aids, det["final"]))
                miss_rows.append(row)
            for a, res in v["outcomes"][kind]:
                if res == "fp" and a["status"] == "gt":
                    fp_rows.append({**base_info, "type": kind, "frame": a["frame"],
                                    **classify_fp(a, v["gt_clusters"], pred, v["gt_boxes"])})
        # 클립(시점)별 보조기구 탐지·연결·확정
        n_gt_aid = sum(len(bs) for bs in gt_aids.values())
        clip = {**base_info, "gt_aid_boxes": n_gt_aid}
        for name in aids_dir:
            # 클래스 무관(파이프라인은 휠체어 / 손에 드는 것만 구분), 클래스까지 맞음(H1의 AP와 같은 기준),
            # 어떤 정답 박스와도 IoU 0.5 미만인 탐지(오탐 박스) 수
            clip[f"det_{name}"] = sum(detected(b, det[name], f) for f, bs in gt_aids.items() for b, _ in bs)
            clip[f"det_cls_{name}"] = sum(detected(b, det[name], f, c) for f, bs in gt_aids.items() for b, c in bs)
            clip[f"det_fp_{name}"] = sum(not any(iou(b, g) >= AID_IOU for g, _ in gt_aids.get(f, []))
                                         for f, ds in det[name].items() for b, _ in ds)
            # 찾은 정답 박스마다 가장 많이 겹친 탐지의 클래스 (지팡이를 목발로 부르는 등의 혼동)
            for cls_name in AID_CLASSES:
                clip[f"as_{cls_name}_{name}"] = 0
            for f, bs in gt_aids.items():
                for b, _ in bs:
                    hits = [(iou(b, d), c) for d, c in det[name].get(f, [])]
                    best = max(hits, default=(0.0, -1))
                    if best[0] >= AID_IOU:
                        clip[f"as_{AID_CLASSES[best[1]]}_{name}"] += 1
        for name, view, gate in (("final", v, rules["min_aid_frames"]), ("base", bv, None)):
            p = view["item"]["pred"]
            g = gate if gate is not None else view["rules"]["min_aid_frames"]
            linked, confirmed = set(), False  # 정답 보조기구가 있는 프레임 중 정답 인물 트랙에 보조기구가 연결된 프레임
            for tr in p["tracks"].values():
                ov = set(overlap_frames(tr, v["gt_boxes"]))
                if not ov:
                    continue
                linked |= ov & set(tr["aid_frames"]) & set(gt_aids)
                confirmed |= confirm_frame(tr["aid_frames"], g) is not None
            clip[f"linked_{name}"] = len(linked)
            clip[f"confirmed_{name}"] = confirmed
        clip["gt_aid_frames"] = len(gt_aids)
        clip_rows.append(clip)
    return pd.DataFrame(miss_rows), pd.DataFrame(fp_rows), pd.DataFrame(clip_rows)


def smoking_analysis(views: list[dict], base_views: list[dict], rules: dict) -> tuple:
    miss_rows, fp_rows = [], []
    for v, bv in zip(views, base_views):
        pred = v["item"]["pred"]
        info = {"clip_id": pred["clip_id"], "session": pred["session"], "camera": pred["camera"],
                "scenario": pred["scenario"]}
        gts = [g for g in v["gt_clusters"] if g["type"] == "smoking"]
        for i, g in enumerate(gts):
            row = {**info, "gt_start": g["frame"], "gt_end": g["end"], "found": v["matched"]["smoking"][i],
                   "found_base": bv["matched"]["smoking"][i]}
            if not row["found"]:
                row.update(classify_smoke_miss(g, pred, v["gt_heads"], rules))
            miss_rows.append(row)
        for a, res in v["outcomes"]["smoking"]:
            if res != "fp":
                continue
            start = gts[0]["frame"] if gts else None
            cause = ("other_person" if a["status"] == "other"
                     else "before_start" if start is not None else "mobility_clip")
            fp_rows.append({**info, "frame": a["frame"], "status": a["status"], "cause": cause,
                            "offset_from_start": None if start is None else a["frame"] - start})
    return pd.DataFrame(miss_rows), pd.DataFrame(fp_rows)


def ladder_row(name: str, items: list[dict], rules: dict) -> dict:
    """규칙 하나를 바꿔 다시 평가한 시점별·융합 교통약자 결과 (개수만)."""
    result = evaluate_clips(items, rules)
    row = {"name": name, "min_aid_frames": rules["min_aid_frames"], "recent_aid_window": rules["recent_aid_window"],
           "fusion": rules.get("fusion", "time"), "gate_other": result["gate"]["other"],
           "gate_gt": result["gate"]["gt"]}
    for scope in ("view", "fused"):
        for kind in MOBILITY_TYPES:
            s = summarize(result[scope][0], kind)
            row[f"{scope}_{kind}_tp"] = s["tp"]
            row[f"{scope}_{kind}_n"] = s["n_gt"]
            row[f"{scope}_{kind}_fp_gt"] = s["fp"] - s["fp_other"]
            row[f"{scope}_{kind}_fp_other"] = s["fp_other"]
    return row


def counts(series: pd.Series, keys) -> dict:
    c = Counter(series)
    return {k: int(c.get(k, 0)) for k in keys}


def sub_counts(df: pd.DataFrame) -> dict:
    """{"원인/세부 원인": 개수}. 세부 원인이 없는 원인은 원인 이름만 쓴다."""
    keys = [c if not isinstance(s, str) else f"{c}/{s}" for c, s in zip(df["cause"], df["sub"])]
    return dict(sorted(Counter(keys).items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--rules", required=True)
    parser.add_argument("--aids", required=True, help="최종 예측에 쓴 보조기구 탐지 캐시 이름")
    parser.add_argument("--base-pred", required=True)
    parser.add_argument("--base-rules", required=True)
    parser.add_argument("--base-aids", required=True)
    args = parser.parse_args()

    paths = load_paths()
    rules, base_rules = load_rules(args.rules), load_rules(args.base_rules)
    items, base_items = load_items(paths, args.pred), load_items(paths, args.base_pred)
    views, base_views = view_results(items, rules), view_results(base_items, base_rules)
    for bv in base_views:
        bv["rules"] = base_rules

    # 저장된 평가 기록과 맞힘 수가 같은지 확인 (같은 정의로 다시 계산했는지 검사)
    for name, vs in ((args.pred, views), (args.base_pred, base_views)):
        record = json.loads((REPO_ROOT / "results" / f"events_{name}.json").read_text(encoding="utf-8"))
        for row in record["rows"]:
            if row["scope"] == "view":
                tp = sum(v["unit"][row["type"]]["tp"] for v in vs)
                assert tp == row["tp"], f"{name} {row['type']} 맞힘 수가 기록과 다르다: {tp} != {row['tp']}"

    aid_dirs = {"final": args.aids, "base": args.base_aids}
    miss, fp, clips = mobility_analysis(views, base_views, rules, aid_dirs, paths)
    smoke_miss, smoke_fp = smoking_analysis(views, base_views, rules)
    # 놓친 이벤트가 하나도 없으면 원인 열이 만들어지지 않으므로 빈 열을 채워 둔다
    for df, cols in ((miss, ("cause", "sub", "aid_frames", "gt_aid_on_track", "det_on_track", "first_overlap_offset")),
                     (fp, ("cause", "sub")), (smoke_miss, ("cause",))):
        for c in cols:
            if c not in df:
                df[c] = None
    ladder = [ladder_row("final", items, rules),
              ladder_row("final_recent0", items, {**rules, "recent_aid_window": 0}),
              ladder_row("final_gate9_recent0", items, {**rules, "min_aid_frames": 9, "recent_aid_window": 0}),
              ladder_row("final_nogate", items, {**rules, "min_aid_frames": 0, "recent_aid_window": 0}),
              ladder_row("base", base_items, base_rules),
              ladder_row("base_recent15", base_items, {**base_rules, "recent_aid_window": 15}),
              ladder_row("base_gate13", base_items, {**base_rules, "min_aid_frames": 13}),
              ladder_row("base_gate13_recent15", base_items, {**base_rules, "min_aid_frames": 13, "recent_aid_window": 15})]

    out_dir = paths.work_dir / "eval"
    for df, tag in ((miss, "mobility"), (fp, "mobility_fp"), (clips, "aid_clips"), (smoke_miss, "smoking"),
                    (smoke_fp, "smoking_fp"), (pd.DataFrame(ladder), "ladder")):
        df.to_csv(out_dir / f"errors_{args.pred}_{tag}.csv", index=False)

    # 저장소에 올리는 요약: 개수만
    summary = {"pred": args.pred, "base_pred": args.base_pred, "rules_file": args.rules, "base_rules_file": args.base_rules,
               "post_hoc": True, "mobility": {}, "mobility_fp_gt": {}, "aid_type": {}, "smoking": {}, "ladder": ladder}
    for kind in MOBILITY_TYPES:
        k = miss[miss["type"] == kind]
        missed = k[~k["found"]]
        nc = missed[missed["cause"] == "not_confirmed"]
        summary["mobility"][kind] = {
            "n_gt": len(k), "found": int(k["found"].sum()), "found_base": int(k["found_base"].sum()),
            "both": int((k["found"] & k["found_base"]).sum()), "final_only": int((k["found"] & ~k["found_base"]).sum()),
            "base_only": int((~k["found"] & k["found_base"]).sum()),
            "miss_causes": counts(missed["cause"], MISS_CAUSES),
            "miss_causes_by_aid": {t: counts(g["cause"], MISS_CAUSES) for t, g in missed.groupby("aid_type")},
            "miss_subcauses": sub_counts(missed),
            # 놓친 입장 가운데 예측 트랙이 정답 라벨 시작보다 먼저 시작한 경우 (입장 후보가 없거나 ±2초보다 이름)
            "track_before_label": int((missed["first_overlap_offset"] < 0).sum()),
            "not_confirmed_zero_link": int((nc["aid_frames"] == 0).sum()),
        }
        f = fp[fp["type"] == kind] if len(fp) else fp
        summary["mobility_fp_gt"][kind] = {"n": len(f), "causes": dict(Counter(f["cause"])) if len(f) else {},
                                           "subcauses": sub_counts(f) if len(f) else {}}
    for t, g in clips.groupby("aid_type"):
        m = miss[miss["aid_type"] == t]
        summary["aid_type"][t] = {
            "clips": len(g), "sessions": int(g["session"].nunique()), "gt_aid_boxes": int(g["gt_aid_boxes"].sum()),
            **{f"{k}_{n}": int(g[f"{k}_{n}"].sum()) for k in ("det", "det_cls", "det_fp") for n in ("final", "base")},
            **{f"as_{c}_{n}": int(g[f"as_{c}_{n}"].sum()) for c in AID_CLASSES for n in ("final", "base")},
            "gt_aid_frames": int(g["gt_aid_frames"].sum()),
            "linked_final": int(g["linked_final"].sum()), "linked_base": int(g["linked_base"].sum()),
            "confirmed_final": int(g["confirmed_final"].sum()), "confirmed_base": int(g["confirmed_base"].sum()),
            **{f"{kind}_{c}": int(m.loc[m["type"] == kind, c].sum()) for kind in MOBILITY_TYPES
               for c in ("found", "found_base")},
            **{f"{kind}_n": int((m["type"] == kind).sum()) for kind in MOBILITY_TYPES},
        }
    sm = smoke_miss[~smoke_miss["found"]]
    summary["smoking"] = {
        "n_gt": len(smoke_miss), "found": int(smoke_miss["found"].sum()), "found_base": int(smoke_miss["found_base"].sum()),
        "final_only": int((smoke_miss["found"] & ~smoke_miss["found_base"]).sum()),
        "base_only": int((~smoke_miss["found"] & smoke_miss["found_base"]).sum()),
        "miss_causes": counts(sm["cause"], SMOKE_CAUSES),
        "fp": len(smoke_fp), "fp_causes": dict(Counter(smoke_fp["cause"])) if len(smoke_fp) else {},
    }
    path = REPO_ROOT / "results" / f"errors_{args.pred}.json"
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=lambda x: x.item()) + "\n",
                    encoding="utf-8", newline="\n")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(json.dumps({k: v for k, v in summary.items() if k != "ladder"}, indent=1, ensure_ascii=False,
                     default=lambda x: x.item()))
    print(pd.DataFrame(ladder).to_string(index=False))
    print(f"저장: {path}, {out_dir}/errors_{args.pred}_*.csv")


if __name__ == "__main__":
    main()
