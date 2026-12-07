"""시점 안 재연결 수치(유사도 기준, 이어 붙일 최대 공백)를 dev 격자에서 고른다(H2).

규칙(docs/preregistration.md 7.3, 결과를 보기 전에 등록)
- 격자: 유사도 기준 0.30~0.95(0.05 간격, 14개) x 최대 공백 3, 6, 9, 15, 30프레임(1, 2, 3, 5, 10초) = 70개.
- 조건: 일반인 확정 0건 + 일반인 알림 0건(시점별·융합의 입장·정지 알림 중 other). 게이트 기준(min_aid_frames)과
  다른 규칙 수치는 --rules 파일 값으로 고정한다(재연결 없이 7.2로 먼저 정한 값. 재연결 뒤 다시 정하지 않는다).
- 조건을 지키는 설정 가운데 dev 이동약자 클립의 IDF1(정답 1명 기준, 프레임을 모두 더해 계산)이 가장 높은 것.
  동률이면 유사도 기준이 높은 쪽(보수적), 그다음 최대 공백이 짧은 쪽. 조건을 지키는 설정이 없으면 재연결하지 않는다.

실행: uv run python scripts/tune_relink.py --emb osnet --aids <최종 탐지기 캐시> --rules configs/rules/<최종>.yaml
출력: WORK_DIR/eval/tune_relink_<emb>.csv, results/h2_relink_dev.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from run_pipeline import load_embeddings, model_aids, view_zones
from tqdm import tqdm

from msevents.bytetrack import track_clip
from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import evaluate_clips, summarize
from msevents.pipeline import DEFAULT_TRACKER, load_rules, process_clip
from msevents.pose import load_pose_cache
from msevents.reid import relink_ids
from msevents.track_eval import evaluate_person, gt_person_boxes
from msevents.zones import load_zones

GRID_SIM = [round(float(x), 2) for x in np.arange(0.30, 0.951, 0.05)]
GRID_GAP = [3, 6, 9, 15, 30]
_DATA: list[dict] = []
_RULES: dict = {}


def _init(args) -> None:
    """작업 프로세스마다 dev 입력을 한 번만 읽어 둔다."""
    global _RULES
    paths = load_paths()
    # 선택 조건은 교통약자(확정·입장·정지)만 본다. 격자마다 학습형 흡연 점수를 붙이지 않으므로 흡연은 규칙 판정기로 둔다
    # (흡연 수치는 선택에 쓰지 않는다).
    _RULES = {**load_rules(args.rules), "smoke_source": "rule"}
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "store"]]
    zones = load_zones(REPO_ROOT / "configs" / "zones" / "entrances.json")
    for row in splits[splits["split"] == "dev"].merge(clips, on="clip_id").to_dict("records"):
        pose = load_pose_cache(paths.pose_cache / args.pose / f"{row['clip_id']}.npz")
        _DATA.append({
            "row": row, "pose": pose, "zones": view_zones(zones, row),
            "emb": load_embeddings(paths.work_dir / "emb" / args.emb / f"{row['clip_id']}.npz", len(pose["frame"])),
            "aids": model_aids(paths.work_dir / "aid" / args.aids / f"{row['clip_id']}.npz", args.aid_conf),
            "ann": json.loads((paths.annotations / f"{row['clip_id']}.json").read_text(encoding="utf-8")),
        })


def run_config(cfg: dict | None) -> dict:
    """설정 하나로 dev 전체를 다시 처리하고 조건·IDF1을 잰다. cfg=None은 재연결 없음(IoU 추적만)."""
    items, track = [], {"idtp": 0, "idfp": 0, "idfn": 0, "fragments": []}
    for d in _DATA:
        row, pose = d["row"], d["pose"]
        pred = process_clip(pose, d["aids"], d["zones"], emb=d["emb"], relink=cfg)
        pred.update(clip_id=row["clip_id"], scenario=row["scenario"], session=row["session"], store=row["store"],
                    camera=row["camera"])
        items.append({"pred": pred, "ann": d["ann"], "zones": d["zones"]})
        if row["scenario"] == "mobility":
            ids = track_clip(pose["frame"], pose["box"], pose["score"], int(pose["n_frames"]), **DEFAULT_TRACKER)
            if cfg is not None:
                ids = relink_ids(pose["frame"], ids, d["emb"], cfg["sim_threshold"], cfg["max_gap"])
            m = evaluate_person(gt_person_boxes(d["ann"]["people"]), pose["frame"], pose["box"], ids)
            for k in ("idtp", "idfp", "idfn"):
                track[k] += m[k]
            track["fragments"].append(m["fragments"])
    result = evaluate_clips(items, _RULES)
    row = {"sim_threshold": None if cfg is None else cfg["sim_threshold"],
           "max_gap": None if cfg is None else cfg["max_gap"],
           "confirmed_other": result["gate"]["other"], "alarm_other": 0,
           "idf1": 2 * track["idtp"] / max(2 * track["idtp"] + track["idfp"] + track["idfn"], 1),
           "fragments_mean": float(np.mean(track["fragments"]))}
    for scope in ("view", "fused"):
        for kind in ("entry", "stop"):
            s = summarize(result[scope][0], kind)
            row["alarm_other"] += s["fp_other"]
            row[f"{scope}_{kind}_recall"] = s["recall"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", required=True, help="WORK_DIR/emb/ 아래 임베딩 캐시 이름 (eval_reid.py로 고른 모델)")
    parser.add_argument("--aids", required=True, help="WORK_DIR/aid/ 아래 최종 탐지기 dev 캐시 이름")
    parser.add_argument("--aid-conf", type=float, default=0.25)
    parser.add_argument("--rules", required=True, help="게이트 기준 등을 고정한 규칙 파일")
    parser.add_argument("--pose", default="yolo26m-pose_640")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    configs = [None] + [{"sim_threshold": s, "max_gap": g} for s, g in itertools.product(GRID_SIM, GRID_GAP)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args,)) as pool:
        rows = list(tqdm(pool.map(run_config, configs), total=len(configs), desc="relink grid"))
    table = pd.DataFrame(rows)
    paths = load_paths()
    table.to_csv(paths.work_dir / "eval" / f"tune_relink_{args.emb}.csv", index=False, lineterminator="\n")

    grid = [r for r in rows if r["sim_threshold"] is not None]
    ok = [r for r in grid if r["confirmed_other"] == 0 and r["alarm_other"] == 0]
    chosen = max(ok, key=lambda r: (r["idf1"], r["sim_threshold"], -r["max_gap"])) if ok else None
    baseline = rows[0]
    print(f"재연결 없음: IDF1 {baseline['idf1']:.3f}, 조각 {baseline['fragments_mean']:.2f}, "
          f"일반인 확정 {baseline['confirmed_other']}, 일반인 알림 {baseline['alarm_other']}")
    print(f"조건을 지킨 설정 {len(ok)}/{len(grid)}개")
    if chosen:
        print(f"선택: 유사도 {chosen['sim_threshold']}, 최대 공백 {chosen['max_gap']}프레임 -> IDF1 {chosen['idf1']:.3f}, "
              f"조각 {chosen['fragments_mean']:.2f}")
    else:
        print("조건을 지키는 설정이 없어 재연결하지 않는다")
    decision = {"emb": args.emb, "aids": args.aids, "rules": args.rules, "baseline": baseline, "chosen": chosen,
                "n_ok": len(ok), "grid": grid}
    out = REPO_ROOT / "results" / "h2_relink_dev.json"
    out.write_text(json.dumps(decision, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
