"""재연결 전후의 추적 평가(eval_tracking.py)를 같은 클립 짝으로 비교한다 (H2 최종 평가, 사전 등록 7.3).

- 지표: 정답 1명당 트랙 조각 수(이동약자 클립은 정답 1명이라 클립 평균), IDF1(모든 클립의 idtp·idfp·idfn을
  더해 계산, dev 재연결 선택과 같은 방식).
- 차이(A - B)와 세션 짝 부트스트랩 95% CI(2,000회, 시드 0). 한 번 뽑은 세션을 두 설정에 똑같이 쓴다.

실행: uv run python scripts/compare_tracking.py --a tracking_test_relink --b tracking_test_bytetrack --name h2_test
      (--a, --b 는 WORK_DIR/eval/ 아래 CSV 이름)
출력: results/<name>.json (요약, 차이와 신뢰구간, 클립별 개수. 박스·라벨 원자료는 없다)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from msevents.config import REPO_ROOT, load_paths

COUNT_COLUMNS = ["clip_id", "session", "camera", "idtp", "idfp", "idfn", "fragments"]


def metrics(t: pd.DataFrame) -> dict:
    idtp, idfp, idfn = t["idtp"].sum(), t["idfp"].sum(), t["idfn"].sum()
    return {"idf1": float(2 * idtp / (2 * idtp + idfp + idfn)), "fragments": float(t["fragments"].mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="비교할 설정 A (예: tracking_test_relink)")
    parser.add_argument("--b", required=True, help="기준 설정 B (예: tracking_test_bytetrack)")
    parser.add_argument("--name", required=True, help="결과 파일 이름 (results/<name>.json)")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    paths = load_paths()
    ta = pd.read_csv(paths.work_dir / "eval" / f"{args.a}.csv").sort_values("clip_id").reset_index(drop=True)
    tb = pd.read_csv(paths.work_dir / "eval" / f"{args.b}.csv").sort_values("clip_id").reset_index(drop=True)
    if ta["clip_id"].tolist() != tb["clip_id"].tolist():
        raise SystemExit("두 평가의 클립 목록이 다릅니다.")
    ma, mb = metrics(ta), metrics(tb)
    by_session = {s: idx.to_numpy() for s, idx in ta.groupby("session").groups.items()}
    keys = sorted(by_session)
    rng = np.random.default_rng(0)
    boot = {m: [] for m in ma}
    for _ in range(args.n_boot):
        idx = np.concatenate([by_session[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        ba, bb = metrics(ta.loc[idx]), metrics(tb.loc[idx])
        for m in ma:
            boot[m].append(ba[m] - bb[m])
    diffs = {m: {"a_minus_b": ma[m] - mb[m], "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
             for m, v in boot.items()}
    out = {"a": args.a, "b": args.b, "clips": len(ta), "sessions": len(keys), "n_boot": args.n_boot,
           "summary": {"a": ma, "b": mb}, "diff": diffs,
           "clips_counts": {"a": ta[COUNT_COLUMNS].to_dict("records"), "b": tb[COUNT_COLUMNS].to_dict("records")}}
    print(f"클립 {len(ta)}개, 세션 {len(keys)}개")
    for m in ma:
        d = diffs[m]
        print(f"  {m}: A {ma[m]:.3f} / B {mb[m]:.3f}, 차이 {d['a_minus_b']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    path = REPO_ROOT / "results" / f"{args.name}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda v: v.item()) + "\n",
                    encoding="utf-8", newline="\n")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
