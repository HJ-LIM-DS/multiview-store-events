"""verify_candidates.py가 고른 크롭 위치를 원본 영상에서 잘라 PNG로 저장한다(H5). 원본 영상을 읽는다(GPU는 안 씀).

크롭은 원본 해상도 그대로 저장한다(크기를 바꾸지 않는다). 검증기마다 입력 크기가 달라서, 크기 맞추기는 검증기가 한다.
같은 crop_id는 한 번만 저장한다. 이미 저장한 크롭은 건너뛰므로 끊겨도 다시 실행하면 이어서 한다.

실행: uv run python scripts/extract_crops.py --name dev_final
출력: WORK_DIR/verify/<name>/crops/<crop_id>.png
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from msevents.config import load_paths
from msevents.embedders import crop_boxes
from msevents.video import read_frames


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="WORK_DIR/verify/ 아래 폴더 이름 (dev_final, train 등)")
    parser.add_argument("--workers", type=int, default=4, help="영상을 동시에 읽는 프로세스 수")
    args = parser.parse_args()

    paths = load_paths()
    root = paths.work_dir / "verify" / args.name
    out_dir = root / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(root / "candidates.csv").drop_duplicates("crop_id")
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
