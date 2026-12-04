"""학습형 흡연 판정기(H6)의 트랙별 입력·정답을 포즈 캐시에서 만들어 한 파일로 저장한다. GPU와 영상은 쓰지 않는다.

추적은 판정 파이프라인과 같은 ByteTrack 설정이라, 같은 클립이면 트랙 번호가 WORK_DIR/pred/ 결과와 같다.
정답 만드는 규칙은 msevents.smoke_seq 설명 참고. test는 만들지 않는다(최종 평가 때 따로).

실행: uv run python scripts/build_smoke_seq.py --splits train dev
출력: WORK_DIR/smoke_seq/<split>.npz
  x (트랙 수, 프레임, 55) float16, y (트랙 수, 프레임) int8, clip_id, session, scenario, track (트랙 번호)
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from tqdm import tqdm

from msevents.bytetrack import track_clip
from msevents.config import load_paths
from msevents.pipeline import DEFAULT_TRACKER
from msevents.pose import load_pose_cache
from msevents.smoke_seq import N_FEATURES, frame_labels, track_features


def one_clip(row: dict, paths, pose_name: str, n_frames_max: int) -> list[dict]:
    pose = load_pose_cache(paths.pose_cache / pose_name / f"{row['clip_id']}.npz")
    ann = json.loads((paths.annotations / f"{row['clip_id']}.json").read_text(encoding="utf-8"))
    n_frames = int(pose["n_frames"])
    ids = track_clip(pose["frame"], pose["box"], pose["score"], n_frames, **DEFAULT_TRACKER)
    out = []
    for tid in np.unique(ids[ids >= 0]):
        idx = np.flatnonzero(ids == tid)
        idx = idx[np.argsort(pose["frame"][idx], kind="stable")]
        frames, boxes, kpts = pose["frame"][idx].astype(int), pose["box"][idx].astype(float), pose["kpt"][idx]
        x = np.zeros((n_frames_max, N_FEATURES), dtype=np.float32)
        y = np.full(n_frames_max, -1, dtype=np.int8)
        x[:n_frames] = track_features(kpts, boxes, frames, n_frames, float(ann["height"]))
        y[:n_frames] = frame_labels(frames, boxes, ann, row["scenario"], n_frames)
        out.append({"x": x.astype(np.float16), "y": y, "clip_id": row["clip_id"], "session": row["session"],
                    "scenario": row["scenario"], "track": int(tid)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "dev"], choices=["train", "dev"])
    parser.add_argument("--pose", default="yolo26m-pose_640")
    parser.add_argument("--workers", type=int, default=4, help="H1 학습과 CPU를 나눠 쓰므로 작게 둔다")
    parser.add_argument("--n-frames", type=int, default=182, help="가장 긴 클립 길이(약 60초 x 3 FPS, 180~182프레임)")
    args = parser.parse_args()

    paths = load_paths()
    splits = pd.read_csv(paths.index / "splits.csv")
    out_dir = paths.work_dir / "smoke_seq"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        rows = splits[splits["split"] == split].to_dict("records")
        tracks: list[dict] = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work = partial(one_clip, paths=paths, pose_name=args.pose, n_frames_max=args.n_frames)
            for part in tqdm(pool.map(work, rows, chunksize=4), total=len(rows), desc=f"smoke_seq {split}"):
                tracks += part
        y = np.stack([t["y"] for t in tracks])
        np.savez_compressed(
            out_dir / f"{split}.npz", x=np.stack([t["x"] for t in tracks]), y=y,
            clip_id=np.array([t["clip_id"] for t in tracks]), session=np.array([t["session"] for t in tracks]),
            scenario=np.array([t["scenario"] for t in tracks]), track=np.array([t["track"] for t in tracks]))
        print(f"{split}: 클립 {len(rows)}개, 트랙 {len(tracks)}개, 양성 프레임 {(y == 1).sum()}, "
              f"음성 프레임 {(y == 0).sum()}, 안 쓰는 프레임 {(y == -1).sum()}")


if __name__ == "__main__":
    main()
