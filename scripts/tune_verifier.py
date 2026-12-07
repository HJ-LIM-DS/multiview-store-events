"""흡연 검증기(H5)의 기준값을 dev에서 고르고(기본), 고른 검증기를 test에서 검증 전후로 비교한다(--selection).

규칙(docs/preregistration.md 7.4, 결과를 보기 전에 등록)
- 후보: 규칙 판정기(smoke_source=rule)의 흡연 알림. 다른 규칙 수치와 융합 방식은 --rules 파일(최종 시스템) 값이다.
- 세션 재현율과 시간당 오경보는 다중 시점 융합 단위(세션)의 흡연 지표다.
- 기준값 후보: 그 검증기의 dev 후보 점수에서 서로 다른 값 사이의 가운데 값들(msevents.verify.threshold_candidates).
- 기준값: 검증 전보다 세션 재현율이 0.05 넘게 떨어지지 않는 기준값 가운데 시간당 오경보가 가장 적은 것.
  동률이면 재현율이 높은 쪽, 그다음 낮은 기준값(msevents.verify.choose_threshold).
- LoRA: 제로샷 VLM(vlm)의 dev 시간당 오경보가 소형 분류기(classifier)보다 많을 때만 시도한다(lora_needed).
- 최종 검증기: 고른 기준값에서 dev 시간당 오경보가 가장 적은 검증기. 동률이면 재현율이 높은 쪽,
  그다음 classifier, vlm, vlm_lora 순서(작고 빠른 쪽).
- 대조군(가설 아님): 2시점 동의 규칙(smoke_min_views=2)을 같은 후보에 적용한 결과를 함께 남긴다.

실행
  dev : uv run python scripts/tune_verifier.py --pred dev_final --rules configs/rules/final.yaml \\
          --scores vlm=<WORK_DIR>/verify/dev_final/scores_vlm.csv classifier=<...>/scores_classifier.csv
  test: uv run python scripts/tune_verifier.py --pred test_final --rules configs/rules/final.yaml \\
          --scores vlm=<...> classifier=<...> --selection results/h5_dev_selection.json --allow-test
        (dev에서 기준값을 고른 검증기를 모두 적용하고, 최종 검증기는 selection의 final로 표시한다)
출력: results/h5_dev_selection.json (dev), results/h5_test.json
      + h5_test_counts_<before/control_views2/after_<검증기>>.json (test, 평가 단위별 개수)
점수 파일(CSV): clip_id, track, frame, score (후보마다 한 줄, 높을수록 흡연)
"""

from __future__ import annotations

import argparse
import copy
import json
import math

import pandas as pd
from eval_events import load_items
from tqdm import tqdm

from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import (
    bootstrap_ci,
    bootstrap_diff_ci,
    counts_record,
    dumps_report,
    evaluate_clips,
    summarize,
)
from msevents.pipeline import load_rules
from msevents.verify import attach_verify_scores, choose_threshold, threshold_candidates

MAX_DROP = 0.05
TIE_ORDER = ("classifier", "vlm", "vlm_lora")  # 최종 검증기 동률일 때 앞선 쪽(작고 빠른 쪽)
KEYS = ("n_gt", "tp", "fp", "dup", "ignored", "recall", "fp_per_hour")


def smoking_row(result: dict, scope: str = "fused") -> dict:
    s = summarize(result[scope][0], "smoking")
    return {k: s[k] for k in KEYS}


def n_alarms(result: dict) -> int:
    """시점별 흡연 알림 수(맞힘 + 오경보 + 중복 + 무시). 검증기를 거친 뒤 남은 후보 수와 같다."""
    return sum(u["smoking"][k] for u in result["view"][0] for k in ("tp", "fp", "dup", "ignored"))


def with_scores(items: list[dict], scores: pd.DataFrame) -> list[dict]:
    """점수를 붙인 복사본(원본 items는 그대로)."""
    out = copy.deepcopy(items)
    for item in out:
        for tr in item["pred"]["tracks"].values():
            tr.pop("verify", None)
    attach_verify_scores([i["pred"] for i in out], scores.to_dict("records"))
    return out


def tune(items: list[dict], rules: dict, scores: pd.DataFrame, base_recall: float) -> dict:
    scored = with_scores(items, scores)
    grid = []
    for t in tqdm(threshold_candidates(scores["score"].tolist()), desc="thresholds", mininterval=5):
        result = evaluate_clips(scored, {**rules, "verify_threshold": t})
        grid.append({"threshold": t, **smoking_row(result), "view_recall": smoking_row(result, "view")["recall"],
                     "n_alarms": n_alarms(result)})
    chosen = choose_threshold(grid, base_recall, MAX_DROP)
    return {"n_scores": len(scores), "chosen": chosen, "n_ok": sum(r["recall"] >= base_recall - MAX_DROP - 1e-9
                                                                   for r in grid), "grid": grid}


def final_choice(verifiers: dict) -> str | None:
    ok = {name: v["chosen"] for name, v in verifiers.items() if v["chosen"] is not None}
    if not ok:
        return None
    order = {n: i for i, n in enumerate(TIE_ORDER)}
    return min(ok, key=lambda n: (ok[n]["fp_per_hour"], -ok[n]["recall"], order.get(n, len(order))))


def json_safe(x):
    """-inf 기준값을 JSON에 쓸 수 있게 문자열로 바꾼다."""
    if isinstance(x, float) and math.isinf(x):
        return "-inf" if x < 0 else "inf"
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_safe(v) for v in x]
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--rules", required=True, help="최종 시스템 규칙 파일 (흡연 규칙 수치, 융합 방식)")
    parser.add_argument("--scores", nargs="+", required=True, help="이름=점수 CSV 경로 (이름: classifier, vlm, vlm_lora)")
    parser.add_argument("--selection", default=None, help="test 모드: dev에서 만든 results/h5_dev_selection.json")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", default="results/h5_dev_selection.json", help="dev 모드 결과 파일 (코드 점검 때만 바꾼다)")
    parser.add_argument("--check", action="store_true",
                        help="코드 점검: test 모드 계산을 dev 결과에 돌려 WORK_DIR/eval/ 에만 쓴다")
    args = parser.parse_args()

    paths = load_paths()
    run_info = json.loads((paths.work_dir / "pred" / args.pred / "run_info.json").read_text(encoding="utf-8"))
    if run_info["split"] == "test" and not (args.allow_test and args.selection):
        raise SystemExit("test는 dev에서 고른 검증기(--selection)로 한 번만 평가합니다. 의도한 실행이면 --allow-test 를 붙이세요.")
    if args.selection and run_info["split"] != "test" and not args.check:
        raise SystemExit("--selection 은 test 평가에만 씁니다.")
    out_dir, prefix = (paths.work_dir / "eval", "h5_check") if args.check else (REPO_ROOT / "results", "h5_test")
    rules = {**load_rules(args.rules), "smoke_source": "rule", "smoke_min_views": 1, "verify_threshold": None}
    scores = {}
    for spec in args.scores:
        name, path = spec.split("=", 1)
        scores[name] = pd.read_csv(path)
    items = load_items(paths, args.pred)
    before = evaluate_clips(items, rules)
    control = evaluate_clips(items, {**rules, "smoke_min_views": 2})
    base = {**smoking_row(before), "n_alarms": n_alarms(before)}
    print(f"검증 전: 세션 재현율 {base['recall']:.3f}, 시간당 오경보 {base['fp_per_hour']:.2f}, 후보 {base['n_alarms']}개")

    if args.selection is None:  # dev: 검증기마다 기준값을 고르고 최종 검증기를 정한다
        verifiers = {name: tune(items, rules, s, base["recall"]) for name, s in scores.items()}
        for name, v in verifiers.items():
            c = v["chosen"]
            print(f"{name}: " + ("조건을 지키는 기준값 없음" if c is None else
                                 f"기준값 {c['threshold']:.4f} -> 재현율 {c['recall']:.3f}, 시간당 오경보 "
                                 f"{c['fp_per_hour']:.2f}, 남은 후보 {c['n_alarms']}개"))
        lora = None
        if verifiers.get("vlm", {}).get("chosen") and verifiers.get("classifier", {}).get("chosen"):
            lora = verifiers["vlm"]["chosen"]["fp_per_hour"] > verifiers["classifier"]["chosen"]["fp_per_hour"]
        final = final_choice(verifiers)
        print(f"LoRA 시도 조건: {lora}, 최종 검증기: {final}")
        out = {"pred": args.pred, "rules_file": args.rules, "rules": rules, "max_drop": MAX_DROP, "before": base,
               "control_views2": smoking_row(control), "verifiers": verifiers, "lora_needed": lora, "final": final}
        path = REPO_ROOT / args.out
        path.write_text(json.dumps(json_safe(out), indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                        newline="\n")
        print(f"저장: {path}")
        return

    # test: dev에서 기준값을 고른 검증기를 모두 적용한다(최종 검증기 + 제로샷 VLM, 사전 등록 8장 2026-12-07).
    # LoRA는 시도하지 않았으므로 없다. 최종 검증기는 selection["final"]이다.
    selection = json.loads((REPO_ROOT / args.selection).read_text(encoding="utf-8"))
    final = selection["final"]
    names = [n for n in selection["verifiers"] if selection["verifiers"][n].get("chosen") and n in scores]
    if final not in names:
        raise SystemExit(f"최종 검증기({final})의 점수 파일이 --scores 에 없습니다.")
    units_b, groups = before["fused"]
    report = {"final": final, "n_candidates": base["n_alarms"], "verifiers": {}}
    results = {"before": before, "control_views2": control}
    for label, res in results.items():
        u, g = res["fused"]
        report[label] = {**smoking_row(res), "n_alarms": n_alarms(res),
                         "recall_ci": bootstrap_ci(u, g, "smoking", "recall", args.n_boot),
                         "fp_per_hour_ci": bootstrap_ci(u, g, "smoking", "fp_per_hour", args.n_boot)}
    for name in names:
        threshold = float(selection["verifiers"][name]["chosen"]["threshold"])
        after = evaluate_clips(with_scores(items, scores[name]), {**rules, "verify_threshold": threshold})
        results[f"after_{name}"] = after
        u, g = after["fused"]
        v = {"threshold": threshold,
             "n_calls": int(scores[name]["crop_id"].nunique()) if "crop_id" in scores[name] else len(scores[name]),
             **smoking_row(after), "n_alarms": n_alarms(after),
             "recall_ci": bootstrap_ci(u, g, "smoking", "recall", args.n_boot),
             "fp_per_hour_ci": bootstrap_ci(u, g, "smoking", "fp_per_hour", args.n_boot)}
        for metric in ("recall", "fp_per_hour"):
            d, lo, hi = bootstrap_diff_ci(u, units_b, groups, "smoking", metric, args.n_boot)
            v[f"diff_{metric}"] = {"after_minus_before": d, "ci": [lo, hi]}
        report["verifiers"][name] = v
    print(json.dumps(json_safe(report), ensure_ascii=False, indent=1))
    out = {"pred": args.pred, "rules_file": args.rules, "rules": rules, "selection": args.selection,
           "n_boot": args.n_boot, "report": json_safe(report)}
    path = out_dir / f"{prefix}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"저장: {path}")
    # 평가 단위(세션·시점)별 개수: CI에서 요약·신뢰구간을 다시 계산할 수 있게 따로 남긴다(박스·라벨 원자료 없음)
    for label, res in results.items():
        counts_path = out_dir / f"{prefix}_counts_{label}.json"
        counts_path.write_text(dumps_report({"label": label, "counts": counts_record(res)}), encoding="utf-8",
                               newline="\n")
        print(f"저장: {counts_path}")


if __name__ == "__main__":
    main()
