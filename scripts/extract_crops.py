"""verify_candidates.py가 고른 크롭 위치를 원본 영상에서 잘라 PNG로 저장한다(H5). 원본 영상을 읽는다(GPU는 안 씀).

크롭은 원본 해상도 그대로 저장한다(크기를 바꾸지 않는다). 검증기마다 입력 크기가 달라서, 크기 맞추기는 검증기가 한다.
같은 crop_id는 한 번만 저장한다. 이미 저장한 크롭은 건너뛰므로 끊겨도 다시 실행하면 이어서 한다.

--person: 얼굴·손 크롭 대신, 같은 시점·같은 프레임의 사람 박스 전체(위아래·좌우 10% 넓힘)를 자른다.
          최종 시스템 알림의 인상착의 문장(scripts/score_vlm.py --alerts) 입력이다. 옷과 머리가 보여야 하므로 사람 전체를 쓴다.

실행: uv run python scripts/extract_crops.py --name dev_final
      uv run python scripts/extract_crops.py --name dev_final_learned --person
출력: WORK_DIR/verify/<name>/crops/<crop_id>.png (--person이면 crops_person/)
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from msevents.config import load_paths
from msevents.embedders import crop_boxes
from msevents.pipeline import track_box_at
from msevents.video import read_frames

PERSON_MARGIN = 0.1  # 사람 박스를 위아래·좌우로 넓히는 비율(포즈 박스가 머리끝·발끝을 조금 자르는 경우가 있다)


def save_clip_crops(group: pd.DataFrame, video: Path, out_dir: Path) -> int:
    """한 영상에서 필요한 프레임만 읽어 크롭을 저장한다. 저장한 개수를 돌려준다."""
    images = read_frames(video, sorted(set(group["crop_frame"].astype(int))))
    n = 0
    for row in group.itertuples():
        image = images.get(int(row.crop_frame))
        if image is None:
            raise RuntimeError(f"{video.name}: {row.crop_frame}번 프레임을 읽지 못했다")
        crop = crop_boxes(image, [[row.x1, row.y1, row.x2, row.y2]])[0]
        cv2.imwrite(str(out_dir / f"{row.crop_id}.png"), crop[:, :, ::-1])  # crop_boxes는 RGB를 준다 -> BGR로 저장
        n += 1
    return n


def person_boxes(table: pd.DataFrame, pred_dir: Path, margin: float = PERSON_MARGIN) -> pd.DataFrame:
    """크롭 위치(crop_clip, crop_track, crop_frame)의 사람 박스를 margin만큼 넓혀 x1~y2 열에 넣은 표를 돌려준다."""
    preds, boxes = {}, []
    for row in table.itertuples():
        if row.crop_clip not in preds:
            preds[row.crop_clip] = json.loads((pred_dir / f"{row.crop_clip}.json").read_text(encoding="utf-8"))
        box = track_box_at(preds[row.crop_clip]["tracks"][str(int(row.crop_track))], int(row.crop_frame))
        if box is None:
            raise RuntimeError(f"{row.crop_id}: 크롭 프레임에 그 트랙의 사람 박스가 없다")
        w, h = box[2] - box[0], box[3] - box[1]
        boxes.append([box[0] - margin * w, box[1] - margin * h, box[2] + margin * w, box[3] + margin * h])
    out = table.copy()
    out[["x1", "y1", "x2", "y2"]] = boxes
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="WORK_DIR/verify/ 아래 폴더 이름 (dev_final, train 등)")
    parser.add_argument("--workers", type=int, default=4, help="영상을 동시에 읽는 프로세스 수")
    parser.add_argument("--person", action="store_true", help="사람 박스 전체를 자른다 (알림 인상착의 문장용)")
    args = parser.parse_args()

    paths = load_paths()
    root = paths.work_dir / "verify" / args.name
    out_dir = root / ("crops_person" if args.person else "crops")
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(root / "candidates.csv").drop_duplicates("crop_id")
    if args.person:
        info = json.loads((root / "candidates_info.json").read_text(encoding="utf-8"))
        table = person_boxes(table, paths.work_dir / "pred" / info["pred"])
    table = table[[not (out_dir / f"{c}.png").exists() for c in table["crop_id"]]]
    videos = pd.read_csv(paths.index / "clips.csv").set_index("clip_id")["video_relpath"]
    groups = [(g, paths.data_root / videos[clip]) for clip, g in table.groupby("crop_clip")]
    print(f"저장할 크롭 {len(table)}개, 영상 {len(groups)}개")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = partial(_run, out_dir=out_dir)
        total = sum(tqdm(pool.map(work, groups), total=len(groups), desc=f"crops {args.name}"))
    print(f"완료: {total}개 -> {out_dir}")


def _run(item: tuple[pd.DataFrame, Path], out_dir: Path) -> int:
    group, video = item
    return save_clip_crops(group, video, out_dir)


if __name__ == "__main__":
    main()
