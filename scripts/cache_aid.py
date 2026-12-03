"""학습한 보조기구 탐지기로 클립의 모든 프레임을 추론해 저장한다 (판정 파이프라인의 입력).

포즈 캐시와 같은 방식이다. 점수 기준은 낮게(0.05) 저장해 두고, 파이프라인에서 --aid-conf로 거른다.
이동약자 클립뿐 아니라 흡연 클립도 추론한다. 흡연 클립의 사람은 모두 일반인이라, 게이트가 일반인을
교통약자로 잘못 확정하는지 재는 음성 데이터가 되기 때문이다.

실행: uv run python scripts/cache_aid.py --run aid_base_s960 --splits dev
      (test는 사전 등록한 평가에서만: --splits test --allow-test)
출력: WORK_DIR/aid/<run>/<clip_id>.npz (frame, box, score, cls, n_frames) 와 cache_info.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import ultralytics
import yaml
from tqdm import tqdm
from ultralytics import YOLO

from msevents.config import load_paths
from msevents.video import iter_batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="WORK_DIR/runs/aid/ 아래 학습 폴더 이름")
    parser.add_argument("--splits", nargs="+", default=["dev"])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if "test" in args.splits and not args.allow_test:
        raise SystemExit("test 분할은 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    run_dir = paths.runs / "aid" / args.run
    imgsz = int(yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))["imgsz"])
    out_dir = paths.work_dir / "aid" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"run": args.run, "weights": "best.pt", "imgsz": imgsz, "conf": args.conf, "half": True,
            "ultralytics": ultralytics.__version__}
    info_path = out_dir / "cache_info.json"
    if info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")) != info:
        raise SystemExit(f"{info_path.name}의 설정이 지금 설정과 다릅니다. 다른 폴더를 쓰거나 기존 캐시를 지우세요.")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "video_relpath", "n_frames"]]
    todo = splits[splits["split"].isin(args.splits)].merge(clips, on="clip_id").sort_values("clip_id")
    todo = todo[[not (out_dir / f"{c}.npz").exists() for c in todo["clip_id"]]]
    print(f"계산할 클립 {len(todo)}개 -> aid/{args.run}/ (입력 {imgsz})")

    model = YOLO(str(run_dir / "weights" / "best.pt"))
    start, total = time.time(), 0
    for row in tqdm(list(todo.itertuples()), desc="aid cache", mininterval=10):
        frames, boxes, scores, classes = [], [], [], []
        n = 0
        for first, images in iter_batches(paths.data_root / row.video_relpath, args.batch):
            results = model.predict(images, imgsz=imgsz, conf=args.conf, half=True, verbose=False)
            for i, r in enumerate(results):
                k = len(r.boxes)
                frames.append(np.full(k, first + i, dtype=np.int32))
                boxes.append(r.boxes.xyxy.cpu().numpy().astype(np.float32).reshape(-1, 4))
                scores.append(r.boxes.conf.cpu().numpy().astype(np.float32))
                classes.append(r.boxes.cls.cpu().numpy().astype(np.int8))
            n = first + len(images)
        if n != row.n_frames:
            print(f"[참고] {row.clip_id}: 영상 {n}프레임, 라벨 {row.n_frames}프레임")
        tmp = out_dir / f"{row.clip_id}.tmp.npz"
        np.savez_compressed(tmp, frame=np.concatenate(frames), box=np.concatenate(boxes),
                            score=np.concatenate(scores), cls=np.concatenate(classes), n_frames=np.int32(n))
        tmp.replace(out_dir / f"{row.clip_id}.npz")
        total += n
    elapsed = time.time() - start
    print(f"완료: 클립 {len(todo)}개, {total}프레임, {elapsed / 60:.1f}분 ({total / max(elapsed, 1e-9):.1f}장/초)")


if __name__ == "__main__":
    main()
