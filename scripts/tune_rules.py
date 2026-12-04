"""dev에서 규칙 수치를 정한다: (1) 흡연 규칙 4개 수치, (2) 교통약자 게이트 기준(min_aid_frames).

선택 규칙은 결과를 보기 전에 정해 둔 것이다(docs/preregistration.md 2장).
- 흡연: 시점별 평가에서 시간당 오경보가 --max-fp-per-hour 이하인 설정 가운데 재현율이 가장 높은 설정.
        재현율이 같으면 오경보가 적은 쪽, 그다음은 window가 짧은 쪽(알림이 빠른 쪽).
- 게이트: 아래 두 조건을 모두 지키는 값 가운데 가장 작은 값.
  (1) 일반인 확정 0건(흡연 클립 전체 + 이동약자 클립의 다른 사람)
  (2) 일반인 알림 0건(시점별·융합 평가의 입장·정지 알림 중 other)
  (2)는 탐지기 결과를 보고 2026-12-04에 더했다. (1)은 확정 순간의 박스로만 세서, 정답 라벨이 빈 프레임에서
  확정된 일반인 트랙은 놓친다. 그런 트랙이 나중에 낸 알림을 (2)로 직접 막는다.
  이 기준은 탐지기 출력에 따라 달라지므로, 보조기구 입력(정답/탐지기)마다 따로 정한다.

실행: uv run python scripts/tune_rules.py --pred dev_gtaid
출력: WORK_DIR/eval/tune_<pred>_smoking.csv, tune_<pred>_gate.csv + 선택 결과 출력
"""

from __future__ import annotations

import argparse
import itertools

import pandas as pd
from eval_events import load_items
from tqdm import tqdm

from msevents.config import load_paths
from msevents.event_eval import evaluate_clips, summarize
from msevents.pipeline import DEFAULT_RULES

SMOKE_GRID = {
    "smoke_near": [0.3, 0.4, 0.5, 0.6, 0.7],
    "smoke_gap": [0.15, 0.25],  # far = near + gap (히스테리시스 폭)
    "smoke_window": [45, 60, 90, 120],  # 15, 20, 30, 40초
    "smoke_k": [2, 3, 4, 5],
}
GATE_GRID = list(range(1, 31))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--max-fp-per-hour", type=float, default=5.0)
    parser.add_argument("--skip-smoking", action="store_true")
    args = parser.parse_args()

    paths = load_paths()
    items = load_items(paths, args.pred)
    out_dir = paths.work_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 게이트 기준: 값을 키우면 일반인 확정은 줄고 재현율도 줄어든다
    rows = []
    for n in tqdm(GATE_GRID, desc="gate"):
        result = evaluate_clips(items, {**DEFAULT_RULES, "min_aid_frames": n})
        row = {"min_aid_frames": n, **{f"confirmed_{k}": v for k, v in result["gate"].items()}}
        for scope in ("view", "fused"):
            for kind in ("entry", "stop"):
                s = summarize(result[scope][0], kind)
                row[f"{scope}_{kind}_recall"] = s["recall"]
                row[f"{scope}_{kind}_fp_other"] = s["fp_other"]
        rows.append(row)
    gate = pd.DataFrame(rows)
    gate.to_csv(out_dir / f"tune_{args.pred}_gate.csv", index=False, lineterminator="\n")
    alarm_other = gate[[f"{s}_{k}_fp_other" for s in ("view", "fused") for k in ("entry", "stop")]].sum(axis=1)
    ok = gate[(gate["confirmed_other"] == 0) & (alarm_other == 0)]
    chosen_gate = int(ok["min_aid_frames"].min()) if len(ok) else None
    print(gate.round(3).to_string(index=False))
    print(f"선택한 게이트 기준: min_aid_frames = {chosen_gate}")
    if args.skip_smoking:
        return

    # 2) 흡연 규칙: 시점별 평가의 재현율과 시간당 오경보, 융합 평가도 함께 기록한다
    rows = []
    grid = list(itertools.product(*SMOKE_GRID.values()))
    for near, gap, window, k in tqdm(grid, desc="smoking"):
        rules = {**DEFAULT_RULES, "smoke_near": near, "smoke_far": near + gap, "smoke_window": window,
                 "smoke_k": k}
        result = evaluate_clips(items, rules)
        row = {"smoke_near": near, "smoke_far": round(near + gap, 3), "smoke_window": window, "smoke_k": k}
        for scope in ("view", "fused"):
            s = summarize(result[scope][0], "smoking")
            row.update({f"{scope}_recall": s["recall"], f"{scope}_fp_per_hour": s["fp_per_hour"],
                        f"{scope}_latency_s": s["latency_median_s"]})
        rows.append(row)
    smoke = pd.DataFrame(rows)
    smoke.to_csv(out_dir / f"tune_{args.pred}_smoking.csv", index=False, lineterminator="\n")
    ok = smoke[smoke["view_fp_per_hour"] <= args.max_fp_per_hour]
    ok = ok.sort_values(["view_recall", "view_fp_per_hour", "smoke_window"], ascending=[False, True, True])
    print(smoke.sort_values("view_recall", ascending=False).head(15).round(3).to_string(index=False))
    if len(ok):
        print(f"선택한 흡연 규칙 (시점별 시간당 오경보 <= {args.max_fp_per_hour}):")
        print(ok.head(1).round(3).to_string(index=False))
    else:
        print("조건을 만족하는 흡연 규칙이 없습니다.")


if __name__ == "__main__":
    main()
