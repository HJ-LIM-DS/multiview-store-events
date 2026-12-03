"""시점별 판정 파이프라인을 한 분할의 모든 클립(이동약자 + 흡연)에 돌려 결과를 저장한다.

보조기구 입력은 두 가지다.
- --aids gt       : 정답 보조기구 박스를 탐지 결과처럼 쓴다(탐지기가 완벽할 때의 상한선 확인용)
- --aids <이름>   : WORK_DIR/aid/<이름>/ 의 탐지기 추론 캐시(scripts/cache_aid.py)를 --aid-conf 이상만 쓴다

실행: uv run python scripts/run_pipeline.py --split dev --aids gt --name dev_gtaid
출력: WORK_DIR/pred/<name>/<clip_id>.json + run_info.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from tqdm import tqdm

from msevents.config import REPO_ROOT, load_paths
from msevents.mobility import AID_CLASSES
from msevents.pipeline import DEFAULT_TRACKER, process_clip
from msevents.pose import load_pose_cache
from msevents.zones import load_zones


def gt_aids(ann: dict) -> dict:
    """정답 보조기구 박스를 탐지 캐시와 같은 형식(frame, box, cls)으로 바꾼다."""
    frames, boxes, classes = [], [], []
    for aid in ann["aids"]:
        frames += aid["frames"]
        boxes += aid["boxes"]
        classes += [AID_CLASSES.index(aid["label"])] * len(aid["frames"])
    return {"frame": np.array(frames, dtype=int), "box": np.array(boxes, dtype=float).reshape(-1, 4),
            "cls": np.array(classes, dtype=int)}


def model_aids(path, conf: float) -> dict:
    with np.load(path) as data:
        keep = data["score"] >= conf
        return {"frame": data["frame"][keep].astype(int), "box": data["box"][keep].astype(float),
                "cls": data["cls"][keep].astype(int)}


def view_zones(zones: dict, row: dict) -> list:
    """클립의 카메라에 해당하는 출입구 구역.

    구역은 이동약자 클립의 고정 카메라에서 만들었다. 같은 지점(BU_DYB)의 흡연 클립은 카메라 코드(CA 등)가 같아도
    실제로는 다른 위치의 카메라라서 구역을 쓰지 않는다.
    """
    if row["scenario"] != "mobility":
        return []
    return zones.get(f"{row['store']}/{row['camera']}", [])


def run_one(row: dict, args, paths, zones: dict) -> str:
    pose = load_pose_cache(paths.pose_cache / args.pose / f"{row['clip_id']}.npz")
    if args.aids == "gt":
        ann = json.loads((paths.annotations / f"{row['clip_id']}.json").read_text(encoding="utf-8"))
        aids = gt_aids(ann)
    else:
        aids = model_aids(paths.work_dir / "aid" / args.aids / f"{row['clip_id']}.npz", args.aid_conf)
    result = process_clip(pose, aids, view_zones(zones, row))
    result.update(clip_id=row["clip_id"], scenario=row["scenario"], session=row["session"],
                  store=row["store"], camera=row["camera"])
    out = paths.work_dir / "pred" / args.name / f"{row['clip_id']}.json"
    out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    return row["clip_id"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["train", "dev", "test"])
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    parser.add_argument("--aids", required=True, help="gt 또는 WORK_DIR/aid/ 아래 캐시 이름")
    parser.add_argument("--aid-conf", type=float, default=0.25, help="보조기구 탐지 점수 기준")
    parser.add_argument("--pose", default="yolo26m-pose_640")
    parser.add_argument("--name", required=True, help="결과 폴더 이름 (WORK_DIR/pred/<name>)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 분할은 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "store"]]
    todo = splits[splits["split"] == args.split].merge(clips, on="clip_id")
    zones = load_zones(REPO_ROOT / "configs" / "zones" / "entrances.json")

    out_dir = paths.work_dir / "pred" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"split": args.split, "aids": args.aids, "aid_conf": None if args.aids == "gt" else args.aid_conf,
            "pose": args.pose, "tracker": DEFAULT_TRACKER, "n_clips": len(todo)}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    rows = todo.to_dict("records")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = partial(run_one, args=args, paths=paths, zones=zones)
        for _ in tqdm(pool.map(work, rows, chunksize=4), total=len(rows), desc=f"pipeline ({args.name})"):
            pass
    print(f"완료: {len(rows)}클립 -> {out_dir}")


if __name__ == "__main__":
    main()
