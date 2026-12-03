"""선정한 포즈 모델로 모든 클립(제외 클립은 빼고)의 사람 박스와 관절을 미리 계산해 저장한다.

이후 단계(추적, 흡연 판정, 교통약자 판정)는 영상을 다시 돌리지 않고 이 캐시만 읽어 빠르게 실험한다.

출력: WORK_DIR/pose/<모델>_<해상도>/<clip_id>.npz 와 cache_info.json
- 이미 계산된 클립은 건너뛰므로, 도중에 멈춰도 다시 실행하면 이어서 계산한다.
- 순서: dev -> train -> test (튜닝에 가장 먼저 필요한 dev부터)

실행: uv run python scripts/cache_pose.py --model yolo26m-pose --imgsz 960
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import ultralytics
from tqdm import tqdm
from ultralytics import YOLO

from msevents.config import load_paths
from msevents.pose import results_to_arrays, save_pose_cache
from msevents.video import iter_batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="예: yolo26m-pose")
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    paths = load_paths()
    out_dir = paths.pose_cache / f"{args.model}_{args.imgsz}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 같은 폴더에 설정이 다른 결과가 섞이지 않도록 설정을 기록하고, 다르면 멈춘다.
    info = {"model": args.model, "imgsz": args.imgsz, "conf": args.conf, "half": True,
            "ultralytics": ultralytics.__version__}
    info_path = out_dir / "cache_info.json"
    if info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")) != info:
        raise SystemExit(f"{info_path.name}의 설정이 지금 설정과 다릅니다. 다른 폴더를 쓰거나 기존 캐시를 지우세요.")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")
    todo = splits[splits["split"] != "excluded"].merge(clips[["clip_id", "video_relpath", "n_frames"]], on="clip_id")
    todo["order"] = todo["split"].map({"dev": 0, "train": 1, "test": 2})
    todo = todo.sort_values(["order", "clip_id"])
    todo = todo[[not (out_dir / f"{c}.npz").exists() for c in todo["clip_id"]]]
    print(f"계산할 클립 {len(todo)}개 -> {out_dir.name}/")

    model = YOLO(str(paths.weights / f"{args.model}.pt"))
    start, total_frames = time.time(), 0
    for row in tqdm(list(todo.itertuples()), desc="pose cache", mininterval=10):
        per_frame = []
        for _, images in iter_batches(paths.data_root / row.video_relpath, args.batch):
            results = model.predict(images, imgsz=args.imgsz, conf=args.conf, half=True, verbose=False)
            per_frame.extend(results_to_arrays(r) for r in results)
        if len(per_frame) != row.n_frames:
            print(f"[참고] {row.clip_id}: 영상 {len(per_frame)}프레임, 라벨 {row.n_frames}프레임")
        save_pose_cache(out_dir / f"{row.clip_id}.npz", per_frame)
        total_frames += len(per_frame)
    elapsed = time.time() - start
    print(f"완료: 클립 {len(todo)}개, {total_frames}프레임, {elapsed / 60:.1f}분 ({total_frames / max(elapsed, 1e-9):.1f}장/초)")


if __name__ == "__main__":
    main()
