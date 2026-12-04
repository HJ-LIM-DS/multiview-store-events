"""저장된 파이프라인 결과(run_pipeline.py)에 규칙 수치를 적용해 이벤트 단위로 평가한다.

평가 정의는 msevents.event_eval 설명 참고. 신뢰구간은 세션 단위 부트스트랩 95%다.

실행: uv run python scripts/eval_events.py --pred dev_gtaid --rules configs/rules/mvp_gtaid.yaml
출력: WORK_DIR/eval/events_<pred>[_<tag>].json (요약표 + 평가 단위별 개수) + 화면 출력
      --record를 붙이면 같은 파일을 저장소의 results/ 에도 쓴다. 보고서(docs/results.md)에 싣는 결과만 붙인다.
      results/ 의 파일에는 개수만 있고 박스·라벨 원자료는 없다. CI가 이 개수로 요약표·신뢰구간·McNemar를
      다시 계산해 저장된 요약, docs/results.md의 표와 맞는지 검사한다(tests/test_results_record.py).
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from run_pipeline import view_zones

from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import counts_record, dumps_report, evaluate_clips, make_report
from msevents.pipeline import load_rules
from msevents.zones import load_zones

SCOPES = {"view": "시점별(그 시점 정답)", "single": "카메라 1대(세션 정답)",
          "best_single": "가장 좋은 카메라 1대(세션 정답)", "fused": "다중 시점 융합(세션 정답)"}
RECORD_DIR = REPO_ROOT / "results"


def load_items(paths, pred_name: str) -> list[dict]:
    """예측 폴더의 클립 결과와 라벨, 구역을 함께 읽는다."""
    zones = load_zones(REPO_ROOT / "configs" / "zones" / "entrances.json")
    items = []
    for path in sorted((paths.work_dir / "pred" / pred_name).glob("C_*.json")):
        pred = json.loads(path.read_text(encoding="utf-8"))
        ann = json.loads((paths.annotations / f"{pred['clip_id']}.json").read_text(encoding="utf-8"))
        items.append({"pred": pred, "ann": ann, "zones": view_zones(zones, pred)})
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="WORK_DIR/pred/ 아래 결과 폴더 이름")
    parser.add_argument("--tag", default="", help="결과 파일 이름에 붙일 설정 이름")
    parser.add_argument("--rules", default=None, help="규칙 설정 파일 (configs/rules/*.yaml)")
    # 아래 값을 주면 설정 파일의 값 대신 쓴다 (실험용)
    parser.add_argument("--min-aid-frames", type=int, default=None)
    parser.add_argument("--smoke-near", type=float, default=None)
    parser.add_argument("--smoke-far", type=float, default=None)
    parser.add_argument("--smoke-window", type=int, default=None)
    parser.add_argument("--smoke-k", type=int, default=None)
    parser.add_argument("--recent-aid-window", type=int, default=None, help="최근 보조기구 조건 (프레임, 0: 끔)")
    parser.add_argument("--smoke-min-views", type=int, default=None, help="2: 흡연 2시점 동의 대조군")
    parser.add_argument("--fusion", choices=["time", "identity"], default=None)
    parser.add_argument("--smoke-source", choices=["rule", "learned"], default=None, help="learned: H6 점수(smoke_score)")
    parser.add_argument("--smoke-threshold", type=float, default=None, help="learned일 때 알림 기준값")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--record", action="store_true", help="보고서에 싣는 결과: 저장소 results/ 에도 쓴다")
    args = parser.parse_args()

    paths = load_paths()
    rules = load_rules(args.rules)
    for key in ("min_aid_frames", "smoke_near", "smoke_far", "smoke_window", "smoke_k", "recent_aid_window",
                "smoke_min_views", "fusion", "smoke_source", "smoke_threshold"):
        if getattr(args, key) is not None:
            rules[key] = getattr(args, key)
    items = load_items(paths, args.pred)
    result = evaluate_clips(items, rules)
    out = make_report(result, args.n_boot)
    out.update(pred=args.pred, rules_file=args.rules, rules=rules, n_clips=len(items),
               n_sessions=len({i["pred"]["session"] for i in items}), counts=counts_record(result))

    table = pd.DataFrame(out["rows"])
    pd.set_option("display.width", 200)
    print(f"클립 {out['n_clips']}개, 세션 {out['n_sessions']}개, 규칙 {rules}")
    print(table.drop(columns=[c for c in table.columns if c.endswith("_ci")]).round(3).to_string(index=False))
    for r in out["rows"]:
        ci = f"재현율 CI [{r['recall_ci'][0]:.3f}, {r['recall_ci'][1]:.3f}]"
        if "f1_ci" in r:
            ci += f", F1 CI [{r['f1_ci'][0]:.3f}, {r['f1_ci'][1]:.3f}]"
        if "fp_per_hour_ci" in r:
            ci += f", 시간당 오경보 CI [{r['fp_per_hour_ci'][0]:.2f}, {r['fp_per_hour_ci'][1]:.2f}]"
        print(f"  {SCOPES[r['scope']]} / {r['type']}: {ci}")
    print(f"교통약자 확정 트랙: {out['gate']} (other = 일반인 확정)")
    for name, t in out["mcnemar_fused_vs_best_single"].items():
        print(f"McNemar 융합 대 가장 좋은 카메라 1대 / {name}: 융합만 찾음 {t['a_only']}, "
              f"카메라 1대만 찾음 {t['b_only']}, p = {t['p_value']:.4f}")

    name = f"events_{args.pred}" + (f"_{args.tag}" if args.tag else "")
    text = dumps_report(out)
    out_dirs = [paths.work_dir / "eval"] + ([RECORD_DIR] if args.record else [])
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"저장: {out_dir / f'{name}.json'}")


if __name__ == "__main__":
    main()
