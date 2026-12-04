"""이벤트 평가(융합 묶기, 짝짓기, 누구 확인) 테스트."""

import numpy as np

from msevents.event_eval import alarm_status, cluster_events, match_unit, mcnemar, summarize


def alarm(kind, frame, status, end=None, view="CA"):
    return {"type": kind, "frame": frame, "end": frame if end is None else end, "alarm_frame": frame,
            "status": status, "view": view}


def test_cluster_merges_views_close_in_time():
    events = [alarm("entry", 10, "gt", view="CA"), alarm("entry", 14, "unknown", view="CB"),
              alarm("entry", 60, "other")]
    clusters = cluster_events(events)
    assert [c["frames"] for c in clusters] == [[10, 14], [60]]
    assert [c["status"] for c in clusters] == ["gt", "other"]


def test_match_counts_tp_dup_fp_and_ignored():
    gt = cluster_events([{"type": "stop", "frame": 30, "end": 50}])
    alarms = [alarm("stop", 34, "gt"), alarm("stop", 90, "gt"), alarm("stop", 120, "unknown"),
              alarm("stop", 32, "other")]
    # 서로 다른 알림이 묶이지 않도록 시점 단위가 아닌 개별 묶음으로 넣는다
    unit = match_unit(gt, [cluster_events([a])[0] for a in alarms], negative=None)
    s = unit["stop"]
    assert (s["tp"], s["fp"], s["fp_other"], s["ignored"]) == (1, 2, 1, 1)


def test_smoking_false_alarm_only_in_negative_time():
    gt = cluster_events([{"type": "smoking", "frame": 100, "end": 160}])
    alarms = [alarm("smoking", 20, "unknown"), alarm("smoking", 120, "gt"), alarm("smoking", 150, "gt"),
              alarm("smoking", 170, "unknown")]
    unit = match_unit(gt, [cluster_events([a])[0] for a in alarms], negative=(0, 94))
    s = unit["smoking"]
    assert (s["tp"], s["dup"], s["fp"], s["ignored"]) == (1, 1, 1, 1)
    assert s["latency"] == [20]


def test_summarize_rates():
    unit = {"stop": {"n_gt": 2, "tp": 1, "fp": 1, "fp_other": 0, "dup": 0, "ignored": 0, "latency": [3]},
            "negative_frames": 3 * 3600}
    s = summarize([unit], "stop")
    assert s["recall"] == 0.5 and s["precision"] == 0.5 and s["fp_per_hour"] == 1.0


def test_alarm_status():
    gt_boxes = {5: np.array([0, 0, 100, 200.0])}
    assert alarm_status({"type": "stop", "frame": 5, "box": [5, 5, 100, 200]}, "mobility", gt_boxes, {}) == "gt"
    assert alarm_status({"type": "stop", "frame": 5, "box": [300, 0, 400, 200]}, "mobility", gt_boxes, {}) == "other"
    assert alarm_status({"type": "stop", "frame": 6, "box": [0, 0, 100, 200]}, "mobility", gt_boxes, {}) == "unknown"
    # 흡연 클립의 교통약자 알림은 정답 사람이 없으므로 일반인
    assert alarm_status({"type": "stop", "frame": 5, "box": [0, 0, 1, 1]}, "smoking", {}, {}) == "other"
    heads = {7: np.array([50, 20.0])}
    assert alarm_status({"type": "smoking", "frame": 7, "box": [0, 0, 100, 200]}, "smoking", {}, heads) == "gt"


def _full_unit(entry_tp, n_frames, latency=(), matched=(True,)):
    """make_report에 넣을 수 있는, 세 종류 개수를 모두 가진 평가 단위."""
    def counts(tp, n_gt, lat, flags):
        return {"n_gt": n_gt, "tp": tp, "fp": 1, "fp_other": 0, "dup": 0, "ignored": 0, "latency": list(lat),
                "matched": list(flags)}
    return {"entry": counts(entry_tp, 1, latency, matched), "stop": counts(0, 1, (), (False,)),
            "smoking": counts(1, 1, (np.int64(9),), (True,)), "negative_frames": n_frames}


def test_counts_record_round_trip_gives_same_report():
    import json

    from msevents.event_eval import counts_record, dumps_report, make_report, result_from_record

    view = [_full_unit(1, 3600, (np.int64(6),)), _full_unit(0, 1800, (), (False,)), _full_unit(1, 900, (3,))]
    result = {"view": (view, ["s1", "s1", "s2"]), "single": (view, ["s1", "s1", "s2"]),
              "best_single": (view[1:], ["s1", "s2"]), "fused": (view[:1] + view[2:], ["s1", "s2"]),
              "gate": {"gt": 3, "other": 0, "unknown": 1}}
    report = make_report(result, n_boot=50)
    saved = json.loads(dumps_report({**report, "counts": counts_record(result)}))
    again = make_report(result_from_record(saved["counts"]), saved["n_boot"])
    assert json.loads(json.dumps(again["rows"])) == json.loads(json.dumps(report["rows"]))  # 튜플·리스트 차이 없애고 비교
    assert again["mcnemar_fused_vs_best_single"] == report["mcnemar_fused_vs_best_single"]
    # 단위 하나가 한 줄에 들어가는지 (파일 크기와 diff를 줄이기 위한 형식)
    text = dumps_report({**report, "counts": counts_record(result)})
    assert '{"entry":{"n_gt":1,"tp":1,"fp":1' in text


def test_mcnemar_counts_discordant_pairs():
    def unit(flags):
        return {"stop": {"matched": flags}}

    fused = [unit([True, True, False]), unit([True])]
    single = [unit([True, False, False]), unit([False])]
    result = mcnemar(fused, single, ("stop",))
    assert (result["a_only"], result["b_only"]) == (2, 0)
    assert 0 < result["p_value"] <= 1


def test_identity_fusion_keeps_other_person_separate():
    """시각만 묶으면 다른 사람(other)의 알림이 정답 인물의 알림에 가려지고, 전역 ID로 묶으면 따로 센다."""
    a = {**alarm("entry", 10, "gt", view="CA"), "track": 1, "global_id": 7}
    b = {**alarm("entry", 12, "other", view="CB"), "track": 4, "global_id": 9}
    c = {**alarm("entry", 13, "gt", view="CB"), "track": 2, "global_id": 7}
    assert len(cluster_events([a, b, c])) == 1
    by_id = cluster_events([a, b, c], by_identity=True)
    assert sorted(len(x["members"]) for x in by_id) == [1, 2]
    gt = cluster_events([{"type": "entry", "frame": 11, "end": 11}])
    unit = match_unit(gt, by_id, negative=None)["entry"]
    assert (unit["tp"], unit["fp"], unit["fp_other"]) == (1, 1, 1)
    # 전역 ID가 없으면 (시점, 트랙)이 다르므로 묶이지 않는다
    assert len(cluster_events([alarm("stop", 5, "gt"), alarm("stop", 6, "gt", view="CB")], by_identity=True)) == 2


def test_view_agreement_keeps_only_smoking_seen_by_two_views():
    from msevents.event_eval import require_view_agreement

    alarms = [alarm("smoking", 100, "gt", view="CA"), alarm("smoking", 104, "gt", view="CB"),
              alarm("smoking", 300, "unknown", view="CA"), alarm("smoking", 310, "unknown", view="CB"),
              alarm("stop", 50, "gt", view="CA")]
    kept = require_view_agreement(alarms, "smoking", 2)
    assert [(a["type"], a["frame"]) for a in kept] == [("smoking", 100), ("smoking", 104), ("stop", 50)]
