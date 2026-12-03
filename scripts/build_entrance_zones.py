"""train·dev 정답 트랙으로 고정 카메라마다 출입구 구역을 만들고 configs/zones/entrances.json 에 저장한다.

방법은 msevents.zones 설명 참고. test는 쓰지 않는다.
--draw 를 붙이면 카메라마다 한 장면 위에 들어온 곳(초록 점)·나간 곳(빨간 원)·구역(노란 사각형)을 그려
WORK_DIR/zones/<지점>_<카메라>.jpg 로 저장한다(눈으로 확인용).

실행: uv run python scripts/build_entrance_zones.py --draw
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from msevents.config import REPO_ROOT, load_paths
from msevents.events import ENTRY_START_MARGIN
from msevents.track_eval import gt_person_boxes
from msevents.zones import box_center, find_entrances

PARAMS = {
    "cluster_dist": 80.0,  # 들어온 곳 점끼리 이 거리(px) 안이면 같은 덩어리
    "margin": 60.0,  # 덩어리를 감싸는 사각형을 넓히는 폭(px). 탐지 박스가 정답보다 조금 늦게 잡혀도 들어오게
    "min_entry_share": 0.25,  # 그 카메라의 들어온 곳 가운데 이 비율 이상이 몰린 덩어리만 후보
    "min_exit_share": 0.25,  # 나간 곳 가운데 이 비율 이상이 구역 안이어야 출입구로 인정
    "start_margin": ENTRY_START_MARGIN,
    "source_splits": ["train", "dev"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draw", action="store_true", help="확인용 그림 저장")
    args = parser.parse_args()

    paths = load_paths()
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "store", "video_relpath", "n_frames"]]
    mob = splits[(splits["scenario"] == "mobility") & splits["split"].isin(PARAMS["source_splits"])]
    mob = mob.merge(clips, on="clip_id")

    views = {}
    for (store, camera), group in mob.groupby(["store", "camera"]):
        entries, exits = [], []
        for row in group.itertuples():
            ann = json.loads((paths.annotations / f"{row.clip_id}.json").read_text(encoding="utf-8"))
            gt = gt_person_boxes(ann["people"])
            if not gt:
                continue
            first, last = min(gt), max(gt)
            if first > PARAMS["start_margin"]:
                entries.append(box_center(gt[first]))
            if last < row.n_frames - 1 - PARAMS["start_margin"]:
                exits.append(box_center(gt[last]))
        entries_arr, exits_arr = np.array(entries).reshape(-1, 2), np.array(exits).reshape(-1, 2)
        zones, candidates = find_entrances(entries_arr, exits_arr, PARAMS["cluster_dist"], PARAMS["margin"],
                                           PARAMS["min_entry_share"], PARAMS["min_exit_share"])
        view = f"{store}/{camera}"
        views[view] = {"zones": [np.round(z, 1).tolist() for z in zones], "n_entry": len(entries),
                       "n_exit": len(exits), "candidates": candidates}
        print(f"{view}: 들어온 곳 {len(entries)}, 나간 곳 {len(exits)}, 구역 {len(zones)}개, 후보 {candidates}")
        if args.draw:
            draw(paths, group.iloc[0], entries_arr, exits_arr, zones, f"{store}_{camera}")

    out = REPO_ROOT / "configs" / "zones" / "entrances.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"params": PARAMS, "views": views}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {out.relative_to(REPO_ROOT)}")


def draw(paths, row, entries: np.ndarray, exits: np.ndarray, zones: list[np.ndarray], name: str) -> None:
    import cv2

    from msevents.video import read_frames

    image = read_frames(paths.data_root / row.video_relpath, [0]).get(0)
    if image is None:
        return
    for x, y in entries:
        cv2.circle(image, (int(x), int(y)), 8, (0, 255, 0), -1)
    for x, y in exits:
        cv2.circle(image, (int(x), int(y)), 12, (0, 0, 255), 3)
    for z in zones:
        cv2.polylines(image, [z.astype(np.int32)], True, (0, 255, 255), 5)
    out_dir = paths.work_dir / "zones"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{name}.jpg"), cv2.resize(image, (960, 540)))


if __name__ == "__main__":
    main()
