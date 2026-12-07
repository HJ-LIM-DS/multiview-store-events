"""같은 예측 결과를 두 설정으로 평가한 기록(eval_events.py --record)을 같은 정답 이벤트로 짝지어 비교한다.

H6 최종 평가(사전 등록 5장·7.4)에 쓴다: A = 학습형 흡연 판정기(최종 시스템), B = 규칙 판정기(같은 예측, --smoke-source rule).
- McNemar 정확 검정: 같은 정답 이벤트를 A만 찾았는지, B만 찾았는지(event_eval.mcnemar).
- 차이(A - B)와 세션 짝 부트스트랩 95% CI(2,000회, 시드 0): 재현율, F1, 시간당 오경보(흡연일 때).
- 단위: 시점별(view)과 다중 시점 융합(fused). 두 기록의 정답 묶음이 같은지 먼저 확인한다.

실행: uv run python scripts/compare_events.py --a results/events_test_final.json \\
          --b results/events_test_final_rulesmoke.json --kind smoking --name h6_test
출력: results/<name>.json
"""

from __future__ import annotations

import argparse
import json

from msevents.config import REPO_ROOT
from msevents.event_eval import bootstrap_diff_ci, mcnemar, result_from_record, summarize

SCOPES = ("view", "fused")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="비교할 시스템 A의 기록 (results/events_*.json)")
    parser.add_argument("--b", required=True, help="기준 시스템 B의 기록")
    parser.add_argument("--kind", default="smoking", choices=["entry", "stop", "smoking"])
    parser.add_argument("--name", required=True, help="결과 파일 이름 (results/<name>.json)")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    rec = {k: json.loads((REPO_ROOT / p).read_text(encoding="utf-8")) for k, p in (("a", args.a), ("b", args.b))}
    if rec["a"]["pred"] != rec["b"]["pred"]:
        raise SystemExit("두 기록의 예측 결과(pred)가 다릅니다. 같은 예측을 다른 설정으로 평가한 기록끼리만 비교합니다.")
    res = {k: result_from_record(r["counts"]) for k, r in rec.items()}
    metrics = ("recall", "f1") + (("fp_per_hour",) if args.kind == "smoking" else ())
    out = {"a": args.a, "b": args.b, "kind": args.kind, "pred": rec["a"]["pred"], "n_boot": args.n_boot, "scopes": {}}
    for scope in SCOPES:
        units_a, groups = res["a"][scope]
        units_b, groups_b = res["b"][scope]
        if groups != groups_b or [u[args.kind]["n_gt"] for u in units_a] != [u[args.kind]["n_gt"] for u in units_b]:
            raise SystemExit(f"{scope}: 두 기록의 평가 단위나 정답 수가 다릅니다.")
        sa, sb = summarize(units_a, args.kind), summarize(units_b, args.kind)
        row = {"a": {m: sa[m] for m in ("n_gt", "tp", "fp", "recall", "precision", "f1", "fp_per_hour",
                                        "latency_median_s")},
               "b": {m: sb[m] for m in ("n_gt", "tp", "fp", "recall", "precision", "f1", "fp_per_hour",
                                        "latency_median_s")},
               "mcnemar": mcnemar(units_a, units_b, (args.kind,))}
        for m in metrics:
            d, lo, hi = bootstrap_diff_ci(units_a, units_b, groups, args.kind, m, args.n_boot)
            row[f"diff_{m}"] = {"a_minus_b": d, "ci": [lo, hi]}
        out["scopes"][scope] = row
        t = row["mcnemar"]
        print(f"[{scope}] A 재현율 {sa['recall']:.3f} F1 {sa['f1']:.3f} / B 재현율 {sb['recall']:.3f} F1 {sb['f1']:.3f}"
              f" | McNemar A만 {t['a_only']}, B만 {t['b_only']}, p = {t['p_value']:.4f}")
        for m in metrics:
            d = row[f"diff_{m}"]
            print(f"    {m} 차이 {d['a_minus_b']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    path = REPO_ROOT / "results" / f"{args.name}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
