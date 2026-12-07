"""보고 수치 검증: 저장소의 평가 기록(results/events_*.json)으로 지표를 다시 계산해 보고서와 맞는지 본다.

정답 라벨과 영상은 저장소에 없으므로 파이프라인을 처음부터 돌릴 수는 없다. 대신 평가 단위별 개수를 커밋해 두고,
- 그 개수로 요약표·세션 부트스트랩 신뢰구간·McNemar를 다시 계산하면 저장된 요약과 같은지
- 다시 계산한 값으로 만든 표 줄이 docs/results.md에 글자 그대로 있는지
를 검사한다. 평가 코드를 고치다 지표 계산이 바뀌거나, 문서 숫자를 손으로 잘못 고치면 CI가 실패한다.
"""

from __future__ import annotations

import json
import math
from functools import cache

import pytest

from msevents.config import REPO_ROOT
from msevents.event_eval import make_report, result_from_record
from msevents.results_tables import LATENCY_HEADER, event_table, latency_rows, mcnemar_text

RECORDS = sorted((REPO_ROOT / "results").glob("events_*.json"))
# results.md에 표가 실린 기록과 표에 쓰는 분할 이름
IN_RESULTS_MD = {"events_dev_base": "dev", "events_test_base": "test", "events_test_final": "test"}


@cache
def load(stem: str) -> tuple[dict, dict]:
    """(저장된 기록, 개수로 다시 계산한 보고). 부트스트랩이 몇 초 걸려 한 번만 계산한다."""
    saved = json.loads((REPO_ROOT / "results" / f"{stem}.json").read_text(encoding="utf-8"))
    return saved, make_report(result_from_record(saved["counts"]), saved["n_boot"])


def same(a, b) -> bool:
    """JSON으로 저장했다 읽은 값과 다시 계산한 값 비교 (실수는 아주 작은 오차, NaN끼리는 같다고 본다)."""
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def test_records_exist():
    assert {p.stem for p in RECORDS} >= set(IN_RESULTS_MD)


@pytest.mark.parametrize("stem", [p.stem for p in RECORDS])
def test_record_counts_reproduce_saved_summary(stem):
    saved, again = load(stem)
    for old, new in zip(saved["rows"], again["rows"], strict=True):
        assert same(old, new), f"{stem} {old['scope']}/{old['type']}: 저장 {old} / 다시 계산 {new}"
    assert same(saved["mcnemar_fused_vs_best_single"], again["mcnemar_fused_vs_best_single"])
    assert saved["gate"] == again["gate"]


@pytest.mark.parametrize("stem, split", IN_RESULTS_MD.items())
def test_results_md_matches_record(stem, split):
    md = (REPO_ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    saved, again = load(stem)
    lines = event_table(again) + [LATENCY_HEADER] + latency_rows(saved["counts"], split)
    lines += list(mcnemar_text(again).values())  # dev는 목록, test는 가설 표(H3, H4) 안에 같은 문구로 있다
    missing = [line for line in lines if line not in md]
    assert not missing, ("docs/results.md의 표가 평가 기록과 다릅니다. scripts/results_tables.py 출력으로 고치세요:\n"
                         + "\n".join(missing))
