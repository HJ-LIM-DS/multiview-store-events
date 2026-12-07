"""데모 영상에 쓸 test 세션 3개를 미리 정한 규칙으로 고른다 (results.md 6장). 지표는 바꾸지 않는다.

데모는 일반화 성능을 보여 주려고 최종 test 평가가 끝난 test 예측(test_final)으로 만든다.
보기 좋은 장면만 손으로 고르지 않도록, 규칙을 이 스크립트와 문서에 먼저 커밋한 뒤 한 번 실행한다.

1. 교통약자 장면: 이동약자 세션 가운데 다중 시점 융합 단위에서 입장 정답을 모두 찾고, 교통약자 오경보(입장·정지)가
   0건인 세션. 정지 정답을 찾은 세션을 앞에 둔다(입장과 정지를 함께 보여 주기 위해). 그다음 시점 수가 많은 쪽,
   그다음 세션 이름순.
2. 흡연 장면: 흡연 세션 가운데 융합 단위에서 흡연 정답을 모두 찾고 오경보가 0건이면서, 시점별로는 그 시점의 흡연을
   놓친 카메라가 하나 이상 있는 세션(한 시점이 놓친 것을 다른 시점이 찾는 장면, results.md 5.5). 그다음 시점 수가
   많은 쪽, 그다음 이름순. 그런 세션이 없으면 놓친 시점 조건만 빼고 고른다.
3. 실패 장면: 시점별 입장 놓침 가운데 오류 분석(results.md 5.1)의 가장 큰 원인인 "예측 트랙이 정답 라벨보다 먼저 시작"
   (timing early, no_candidate의 clip_start·outside_zone)인 것. 시작 차이(트랙 시작 - 라벨 시작)가 그 놓침들의
   중앙값에 가장 가까운 것, 동률이면 클립 이름순.

실행: uv run python scripts/select_demo.py --allow-test
      (먼저 scripts/analyze_errors.py로 WORK_DIR/eval/errors_test_final_mobility.csv를 만들어 둔다)
출력: WORK_DIR/demo/selection.json, 화면 출력
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from eval_events import load_items

from msevents.config import load_paths
from msevents.event_eval import evaluate_clips
from msevents.pipeline import load_rules

EARLY_START = {("timing", "early"), ("no_candidate", "clip_start"), ("no_candidate", "outside_zone")}


def fused_by_session(result: dict) -> dict[str, dict]:
    units, groups = result["fused"]
    return dict(zip(groups, units))


def views_by_session(items: list[dict], result: dict) -> dict[str, list[tuple[str, dict]]]:
    """세션마다 [(카메라, 시점별 단위)]. evaluate_clips의 view 단위는 items와 같은 순서다."""
    units, groups = result["view"]
    out: dict[str, list] = {}
    for item, unit, session in zip(items, units, groups):
        out.setdefault(session, []).append((item["pred"]["camera"], unit))
    return out


def pick_mobility(items: list[dict], result: dict) -> dict:
    fused, views = fused_by_session(result), views_by_session(items, result)
    scenario = {i["pred"]["session"]: i["pred"]["scenario"] for i in items}
    rows = []
    for s, u in fused.items():
        e, st = u["entry"], u["stop"]
        if scenario[s] != "mobility" or e["n_gt"] == 0 or e["tp"] < e["n_gt"] or e["fp"] + st["fp"] > 0:
            continue
        rows.append({"session": s, "n_views": len(views[s]), "entry": f"{e['tp']}/{e['n_gt']}",
                     "stop": f"{st['tp']}/{st['n_gt']}", "stop_found": st["tp"] > 0})
    if not rows:
        raise SystemExit("규칙 1을 만족하는 교통약자 세션이 없다")
    rows.sort(key=lambda r: (not r["stop_found"], -r["n_views"], r["session"]))
    return {**rows[0], "n_candidates": len(rows)}


def pick_smoking(items: list[dict], result: dict) -> dict:
    fused, views = fused_by_session(result), views_by_session(items, result)
    rows = []
    for s, u in fused.items():
        sm = u["smoking"]
        if sm["n_gt"] == 0 or sm["tp"] < sm["n_gt"] or sm["fp"] > 0:
            continue
        missed = [cam for cam, v in views[s] if v["smoking"]["tp"] < v["smoking"]["n_gt"]]
        rows.append({"session": s, "n_views": len(views[s]), "missed_views": missed})
    with_miss = [r for r in rows if r["missed_views"]]
    pool = with_miss or rows
    if not pool:
        raise SystemExit("규칙 2를 만족하는 흡연 세션이 없다")
    pool.sort(key=lambda r: (-r["n_views"], r["session"]))
    return {**pool[0], "n_candidates": len(pool), "missed_view_rule": bool(with_miss)}


def pick_failure(errors: pd.DataFrame) -> dict:
    miss = errors[(errors["type"] == "entry") & (~errors["found"].astype(bool))]
    early = miss[[(c, s) in EARLY_START for c, s in zip(miss["cause"], miss["sub"])]]
    early = early[early["first_overlap_offset"] < 0]
    if early.empty:
        raise SystemExit("규칙 3을 만족하는 입장 놓침이 없다")
    median = float(np.median(early["first_overlap_offset"]))
    early = early.assign(dist=(early["first_overlap_offset"] - median).abs()).sort_values(["dist", "clip_id"])
    r = early.iloc[0]
    return {"clip_id": r["clip_id"], "session": r["session"], "camera": r["camera"], "cause": r["cause"],
            "sub": r["sub"], "gt_frame": int(r["gt_frame"]), "start_offset_frames": int(r["first_overlap_offset"]),
            "median_offset_frames": median, "n_candidates": len(early)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="test_final")
    parser.add_argument("--rules", default="configs/rules/final.yaml")
    parser.add_argument("--allow-test", action="store_true",
                        help="최종 test 평가가 끝난 뒤 데모 선택에만 쓴다 (지표·수치는 바꾸지 않는다)")
    args = parser.parse_args()
    if args.pred.startswith("test") and not args.allow_test:
        raise SystemExit("test 예측을 읽습니다. 최종 평가 뒤 데모 선택이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    items = load_items(paths, args.pred)
    result = evaluate_clips(items, load_rules(args.rules))
    errors = pd.read_csv(paths.work_dir / "eval" / f"errors_{args.pred}_mobility.csv")
    selection = {"pred": args.pred, "rules_file": args.rules, "mobility": pick_mobility(items, result),
                 "smoking": pick_smoking(items, result), "failure": pick_failure(errors)}
    out = paths.work_dir / "demo" / "selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(selection, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
