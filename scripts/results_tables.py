"""저장소의 평가 기록(results/events_*.json)으로 docs/results.md에 붙일 표를 출력한다.

기록의 개수로 지표를 다시 계산해서 표를 만든다(저장된 요약을 그대로 옮기지 않는다).
CI(tests/test_results_record.py)는 같은 방법으로 만든 줄이 results.md에 그대로 있는지 검사한다.
실행: uv run python scripts/results_tables.py [--only events_test_base]
"""

from __future__ import annotations

import argparse
import json

from msevents.config import REPO_ROOT
from msevents.event_eval import make_report, result_from_record
from msevents.results_tables import LATENCY_HEADER, event_table, latency_rows, mcnemar_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="이 이름의 기록만 출력 (예: events_test_base)")
    args = parser.parse_args()

    for path in sorted((REPO_ROOT / "results").glob("events_*.json")):
        if args.only and path.stem != args.only:
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        report = make_report(result_from_record(saved["counts"]), saved["n_boot"])
        split = saved["pred"].split("_")[0]
        print(f"## {path.stem} (예측 {saved['pred']}, 규칙 {saved['rules_file']}, 클립 {saved['n_clips']}개, "
              f"세션 {saved['n_sessions']}개)\n")
        print("\n".join(event_table(report)))
        print(f"\n{LATENCY_HEADER}\n|---|---|---|---|")
        print("\n".join(latency_rows(saved["counts"], split)))
        print()
        for name, text in mcnemar_text(report).items():
            print(f"McNemar {name}: {text}")
        print(f"교통약자 확정 트랙: {saved['gate']} (other = 일반인 확정)\n")


if __name__ == "__main__":
    main()
