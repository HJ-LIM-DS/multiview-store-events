"""docs/results.md에 싣는 이벤트 평가 표를 저장소의 평가 기록(results/events_*.json)에서 만든다.

표를 손으로 옮겨 적으면 숫자가 어긋날 수 있다. 그래서 results.md의 이벤트 표는 이 모듈이 만든 줄을 그대로 붙이고,
CI(tests/test_results_record.py)가 기록의 개수로 지표를 다시 계산해 만든 줄이 results.md에 그대로 있는지 검사한다.
정답 라벨은 저장소에 올리지 않으므로, 기록에는 평가 단위별 개수만 있다(msevents.event_eval.counts_record).

표를 화면에 출력: uv run python scripts/results_tables.py
"""

from __future__ import annotations

import math

import numpy as np

from msevents.event_eval import SCOPES, alarm_latency, result_from_record
from msevents.events import FPS

EVENT_HEADER = ("| 단위 | 입장 재현율 [95% CI] | 입장 F1 | 정지 재현율 (맞힘/정답) | 정지 F1 "
                "| 흡연 재현율 [95% CI] | 흡연 시간당 오경보 [95% CI] | 흡연 감지 지연 |")
LATENCY_HEADER = "| 분할 | 단위 | 입장 지연 중앙값 (최대) | 정지 지연 중앙값 (최대) |"
MCNEMAR_NAMES = {"mobility(entry+stop)": "교통약자", "smoking": "흡연"}


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt3(x: float) -> str:
    """재현율·F1처럼 0~1인 값: 소수 셋째 자리."""
    return "-" if _nan(x) else f"{x:.3f}"


def fmt_rate(x: float) -> str:
    """시간당 오경보: 10 미만은 소수 둘째 자리(3.85), 10 이상은 첫째 자리(15.8). 유효숫자 3자리에 맞춘다."""
    if _nan(x):
        return "-"
    return f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def fmt_p(p: float) -> str:
    """McNemar p값: 유효숫자 2자리(0.031, 0.25, 0.5). 1에 가까우면 1.0."""
    return "1.0" if p >= 0.995 else f"{p:.2g}"


def _ci(ci, fmt) -> str:
    lo, hi = ci
    return "" if _nan(lo) or _nan(hi) else f" [{fmt(lo)}, {fmt(hi)}]"


def _seconds(frames: float) -> str:
    return f"{frames / FPS + 0.0:.1f}초"  # + 0.0: -0.0을 0.0으로


def event_table(report: dict) -> list[str]:
    """make_report 결과를 네 단위(시점별, 카메라 1대, 가장 좋은 카메라 1대, 다중 시점 융합) 표의 줄 목록으로 만든다."""
    rows = {(r["scope"], r["type"]): r for r in report["rows"]}
    lines = [EVENT_HEADER, "|---|---|---|---|---|---|---|---|"]
    for scope, name in SCOPES.items():
        e, s, k = rows[(scope, "entry")], rows[(scope, "stop")], rows[(scope, "smoking")]
        latency = "-" if _nan(k["latency_median_s"]) else f"{k['latency_median_s'] + 0.0:.1f}초"
        cells = [
            name,
            fmt3(e["recall"]) + _ci(e["recall_ci"], fmt3),
            fmt3(e["f1"]),
            f"{fmt3(s['recall'])} ({s['tp']}/{s['n_gt']})",
            fmt3(s["f1"]),
            fmt3(k["recall"]) + _ci(k["recall_ci"], fmt3),
            fmt_rate(k["fp_per_hour"]) + _ci(k["fp_per_hour_ci"], fmt_rate),
            latency,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def latency_rows(record: dict, split: str) -> list[str]:
    """교통약자 알림 지연(이벤트 시각 -> 실제 알림 시각) 표의 줄. 시점별과 다중 시점 융합 단위만 보인다."""
    result = result_from_record(record)
    lines = []
    for scope in ("view", "fused"):
        cells = []
        for kind in ("entry", "stop"):
            lat = alarm_latency(result[scope][0], kind)
            cells.append(f"{_seconds(float(np.median(lat)))} ({_seconds(max(lat))})" if lat else "-")
        lines.append(f"| {split} | {SCOPES[scope]} | {cells[0]} | {cells[1]} |")
    return lines


def mcnemar_text(report: dict) -> dict[str, str]:
    """융합 대 가장 좋은 카메라 1대 McNemar 결과를 results.md에 쓰는 문구로 만든다."""
    out = {}
    for key, t in report["mcnemar_fused_vs_best_single"].items():
        out[MCNEMAR_NAMES[key]] = (f"융합만 찾은 이벤트 {t['a_only']}건, 카메라 1대만 찾은 이벤트 {t['b_only']}건, "
                                   f"p = {fmt_p(t['p_value'])}")
    return out
