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


def test_mcnemar_counts_discordant_pairs():
    def unit(flags):
        return {"stop": {"matched": flags}}

    fused = [unit([True, True, False]), unit([True])]
    single = [unit([True, False, False]), unit([False])]
    result = mcnemar(fused, single, ("stop",))
    assert (result["a_only"], result["b_only"]) == (2, 0)
    assert 0 < result["p_value"] <= 1
