"""포즈 캐시의 사람 탐지마다 외형 임베딩을 계산해 저장한다(H2). GPU와 원본 영상을 쓴다.

출력 줄 순서는 포즈 캐시와 같다(탐지 한 줄 = 임베딩 한 줄). 파이프라인·평가는 이 순서로 맞춰 읽는다.
모델 추론 시간만 따로 재서 run_info.json에 초당 크롭 수로 남긴다(임베딩 모델 비교에서 '더 빠른 쪽'을 고를 때 쓴다).
test 분할은 사전 등록한 평가에서만 쓰므로 --allow-test 없이는 실행하지 않는다.

실행: uv run python scripts/cache_embeddings.py --model osnet --split dev
출력: WORK_DIR/emb/<model>/<clip_id>.npz (emb float16 (탐지 수, D)) + run_info.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from msevents.config import load_paths
from msevents.embedders import Embedder, crop_boxes
from msevents.pose import load_pose_cache
from msevents.video import read_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["osnet", "dinov2"])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    parser.add_argument("--pose", default="yolo26m-pose_640")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 분할은 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    out_dir = paths.work_dir / "emb" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "video_relpath"]]
    todo = splits[splits["split"] == args.split].merge(clips, on="clip_id").sort_values("clip_id")
    todo = todo[[not (out_dir / f"{c}.npz").exists() for c in todo["clip_id"]]]
    print(f"계산할 클립 {len(todo)}개 -> emb/{args.model}/")

    embedder = Embedder(args.model, paths.weights)
    model_s, n_crops = 0.0, 0
    for row in tqdm(list(todo.itertuples()), desc=f"embeddings ({args.model})", mininterval=10):
        pose = load_pose_cache(paths.pose_cache / args.pose / f"{row.clip_id}.npz")
        frames = pose["frame"].astype(int)
        images = read_frames(paths.data_root / row.video_relpath, sorted(set(frames.tolist())))
        crops = []
        for k, f in enumerate(frames):
            crops += crop_boxes(images[int(f)], pose["box"][k:k + 1])
        out = []
        for i in range(0, len(crops), args.batch):
            torch.cuda.synchronize()
            start = time.perf_counter()
            out.append(embedder(crops[i:i + args.batch]))
            torch.cuda.synchronize()
            model_s += time.perf_counter() - start
        n_crops += len(crops)
        emb = np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)
        np.savez_compressed(out_dir / f"{row.clip_id}.npz", emb=emb.astype(np.float16))

    info_path = out_dir / f"run_info_{args.split}.json"
    info = {"model": args.model, "split": args.split, "pose": args.pose, "batch": args.batch, "n_crops": n_crops,
            "model_seconds": model_s, "crops_per_s": n_crops / model_s if model_s else None,
            "gpu": torch.cuda.get_device_name(0)}
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"완료: 크롭 {n_crops}개, 모델 추론 {model_s:.1f}초 ({info['crops_per_s'] or 0:.0f}개/초)")


if __name__ == "__main__":
    main()
