"""학습을 마친 흡연 판정기(H6)로 한 분할의 트랙 프레임마다 점수를 매겨 저장한다. GPU는 쓰지 않는다.

train_smoke_model.py가 dev 점수를 만들 때와 같은 방식이다(트랙이 보이는 프레임마다, 그 프레임에서 끝나는 창으로).
최종 test 평가에서 run_pipeline.py --smoke-model 이 읽을 점수 파일을 만드는 데 쓴다.
--split dev 로 돌리면 학습 때 만든 dev_scores.npz와 같은지 확인할 수 있다(--check).

실행: uv run python scripts/score_smoke_model.py --model gru_s1 --split dev --check
      uv run python scripts/score_smoke_model.py --model gru_s1 --split test --allow-test   (최종 평가 때)
입력: WORK_DIR/smoke_seq/<split>.npz (build_smoke_seq.py), WORK_DIR/smoke_model/<model>/model.pt
출력: WORK_DIR/smoke_model/<model>/<split>_scores.npz (dev는 덮어쓰지 않고 dev_rescored.npz로 쓴다)
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from msevents.config import load_paths
from msevents.smoke_model import ARCHS, padded, predict

OBS_COLUMN = 53  # smoke_seq 특징에서 '트랙이 보임' 열 (train_smoke_model.py와 같다)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="WORK_DIR/smoke_model 아래 폴더 이름 (예: gru_s1)")
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="dev에서 학습 때 만든 점수와 같은지 비교한다")
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 분할은 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    torch.set_num_threads(args.threads)
    paths = load_paths()
    run_dir = paths.work_dir / "smoke_model" / args.model
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    model = ARCHS[ckpt["arch"]]()
    model.load_state_dict(ckpt["state_dict"])

    data = np.load(paths.work_dir / "smoke_seq" / f"{args.split}.npz")
    idx, t = np.nonzero(data["x"][:, :, OBS_COLUMN] > 0.5)
    with torch.no_grad():
        scores = predict(model, padded(data["x"]), idx, t).astype(np.float32)
    name = "dev_rescored.npz" if args.split == "dev" else f"{args.split}_scores.npz"
    np.savez_compressed(run_dir / name, track_index=idx, frame=t, score=scores,
                        clip_id=data["clip_id"], track=data["track"])
    print(f"{args.split}: 트랙 {len(data['track'])}개, 점수 {len(scores)}개 -> {run_dir / name}")

    if args.check:
        ref = np.load(run_dir / "dev_scores.npz")
        same_rows = all(np.array_equal(ref[k], v) for k, v in
                        {"track_index": idx, "frame": t, "clip_id": data["clip_id"], "track": data["track"]}.items())
        diff = float(np.abs(ref["score"] - scores).max()) if same_rows else float("nan")
        print(f"학습 때 점수와 비교: 행 일치 {same_rows}, 점수 최대 차이 {diff:.2e}")
        if not same_rows or diff > 1e-5:
            raise SystemExit("학습 때 만든 dev 점수와 다르다")


if __name__ == "__main__":
    main()
