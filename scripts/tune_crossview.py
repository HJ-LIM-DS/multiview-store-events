"""시점 간 연결 유사도 기준을 dev에서 고른다(H2).

규칙(docs/preregistration.md 7.3, 결과를 보기 전에 등록)
- 후보 기준: 0.30~0.99(0.01 간격). 다른 카메라에서 3프레임 이상 함께 보인 트랙 쌍만 연결 후보다(msevents.reid.link_views).
- 기준마다 세션별로 전역 ID를 붙이고 짝 단위로 센다(msevents.reid.pair_counts).
  참 쌍 = 두 트랙 모두 정답 인물, 거짓 쌍 = 한쪽만 정답 인물. 둘 다 다른 사람인 쌍은 정답이 없어 세지 않는다.
- 정밀도(같은 전역 ID가 된 쌍 중 참 쌍 비율) 0.95 이상인 기준 가운데 재현율(참 쌍 중 같은 전역 ID가 된 비율)이
  가장 높은 기준. 동률이면 높은 기준. 0.95를 넘는 기준이 없으면 시점 간 연결을 하지 않는다(트랙마다 다른 전역 ID).

입력은 run_pipeline.py --emb 로 만든(트랙마다 대표 벡터 "emb"가 있는) dev 결과 폴더다. 재연결을 쓰기로 했으면
재연결한 결과 폴더를 준다.

실행: uv run python scripts/tune_crossview.py --pred dev_final_relink
출력: results/h2_crossview_dev.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from eval_events import load_items
from eval_reid import clip_labels
from tqdm import tqdm

from msevents.config import REPO_ROOT, load_paths
from msevents.reid import link_views, pair_counts, track_identity

THRESHOLDS = [round(float(x), 2) for x in np.arange(0.30, 0.991, 0.01)]
MIN_OVERLAP = 3
MIN_PRECISION = 0.95


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()

    sessions: dict[str, list[tuple[dict, int]]] = {}
    for item in load_items(load_paths(), args.pred):
        pred = item["pred"]
        for tr in pred["tracks"].values():
            label, _ = clip_labels(item["ann"], pred["scenario"], np.asarray(tr["frames"]), np.asarray(tr["boxes"]))
            track = {"view": pred["camera"], "frames": tr["frames"], "emb": np.asarray(tr["emb"])}
            sessions.setdefault(pred["session"], []).append((track, track_identity(label)))

    rows = []
    for thr in tqdm(THRESHOLDS, desc="cross-view"):
        c = {"tp": 0, "fp": 0, "n_true": 0}
        for members in sessions.values():
            tracks = [t for t, _ in members]
            gids = link_views(tracks, thr, MIN_OVERLAP)
            for k, v in pair_counts(tracks, gids, [i for _, i in members], MIN_OVERLAP).items():
                c[k] += v
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
        rows.append({"threshold": thr, **c, "precision": precision,
                     "recall": c["tp"] / c["n_true"] if c["n_true"] else float("nan")})

    ok = [r for r in rows if r["precision"] >= MIN_PRECISION]
    chosen = max(ok, key=lambda r: (r["recall"], r["threshold"])) if ok else None
    n_ident = [i for m in sessions.values() for _, i in m]
    print(f"트랙 {len(n_ident)}개: 정답 인물 {n_ident.count(1)}, 다른 사람 {n_ident.count(0)}, 애매 {n_ident.count(-1)}")
    if chosen:
        print(f"선택: 기준 {chosen['threshold']} -> 정밀도 {chosen['precision']:.3f}, 재현율 {chosen['recall']:.3f} "
              f"(참 쌍 {chosen['n_true']})")
    else:
        print(f"정밀도 {MIN_PRECISION} 이상인 기준이 없어 시점 간 연결을 하지 않는다")
    decision = {"pred": args.pred, "min_overlap": MIN_OVERLAP, "min_precision": MIN_PRECISION, "chosen": chosen,
                "tracks": {"gt": n_ident.count(1), "other": n_ident.count(0), "ambiguous": n_ident.count(-1)},
                "grid": rows}
    out = REPO_ROOT / "results" / "h2_crossview_dev.json"
    out.write_text(json.dumps(decision, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
