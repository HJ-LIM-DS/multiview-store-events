"""저장된 파이프라인 결과(run_pipeline.py)에 규칙 수치를 적용해 이벤트 단위로 평가한다.

평가 정의는 msevents.event_eval 설명 참고. 신뢰구간은 세션 단위 부트스트랩 95%다.

실행: uv run python scripts/eval_events.py --pred dev_gtaid --rules configs/rules/mvp_gtaid.yaml
출력: WORK_DIR/eval/events_<pred>[_<tag>].json (요약표) + 화면 출력
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from run_pipeline import view_zones

from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import bootstrap_ci, evaluate_clips, mcnemar, summarize
from msevents.pipeline import load_rules
from msevents.zones import load_zones

SCOPES = {"view": "시점별(그 시점 정답)", "single": "카메라 1대(세션 정답)",
          "best_single": "가장 좋은 카메라 1대(세션 정답)", "fused": "다중 시점 융합(세션 정답)"}


def load_items(paths, pred_name: str) -> list[dict]:
    """예측 폴더의 클립 결과와 라벨, 구역을 함께 읽는다."""
    zones = load_zones(REPO_ROOT / "configs" / "zones" / "entrances.json")
    items = []
    for path in sorted((paths.work_dir / "pred" / pred_name).glob("C_*.json")):
        pred = json.loads(path.read_text(encoding="utf-8"))
        ann = json.loads((paths.annotations / f"{pred['clip_id']}.json").read_text(encoding="utf-8"))
        items.append({"pred": pred, "ann": ann, "zones": view_zones(zones, pred)})
    return items


def report(result: dict, n_boot: int) -> dict:
    """세 단위 x 세 종류의 지표와 신뢰구간을 표로 만든다."""
    rows = []
    for scope in SCOPES:
        units, groups = result[scope]
        for kind in ("entry", "stop", "smoking"):
            s = summarize(units, kind)
            row = {"scope": scope, "type": kind, **{k: s[k] for k in ("n_gt", "tp", "fp", "fp_other", "dup",
                                                                      "ignored", "recall", "precision", "f1")}}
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
             for name, kinds in {"mobility(entry+stop)": ("entry", "stop"), "smoking": ("smoking",)}.items()}
    return {"rows": rows, "gate": result["gate"], "mcnemar_fused_vs_best_single": tests}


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
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    paths = load_paths()
    rules = load_rules(args.rules)
    for key in ("min_aid_frames", "smoke_near", "smoke_far", "smoke_window", "smoke_k"):
        if getattr(args, key) is not None:
            rules[key] = getattr(args, key)
    items = load_items(paths, args.pred)
    out = report(evaluate_clips(items, rules), args.n_boot)
    out.update(pred=args.pred, rules_file=args.rules, rules=rules, n_clips=len(items),
               n_sessions=len({i["pred"]["session"] for i in items}))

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

    out_dir = paths.work_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"events_{args.pred}" + (f"_{args.tag}" if args.tag else "")
    (out_dir / f"{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
