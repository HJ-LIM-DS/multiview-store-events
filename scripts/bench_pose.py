"""포즈 모델 선정 벤치마크: 모델 크기 x 입력 해상도별 정확도(PCK)와 속도를 잰다.

선정 규칙(결과를 보기 전에 정함)
  전체 PCK@0.1이 최고값에서 1%p 안에 드는 설정 가운데, 배치 16 처리량이 가장 높은 설정을 고른다.

정확도
- dev 분할에서 관절 정답이 있는 클립을 시나리오별로 최대 --clips개 뽑고, 클립마다 프레임 --frames장을 고르게 뽑는다.
- 정답 관절(어깨·팔꿈치·손·엉덩이·무릎·발 12개)과 COCO 관절을 짝지어 PCK@0.1을 잰다.
- 라벨의 좌우 기준(사람 기준인지 화면 기준인지)을 확인하려고, 좌우를 뒤집어 짝지은 PCK도 함께 잰다.

속도 (FP16, 원본 1920x1080 프레임을 그대로 넣어 전처리·후처리까지 포함)
- 배치 1 지연 시간(p50, p95): 카메라 한 대의 프레임을 들어오는 즉시 처리할 때
- 배치 16 처리량(장/초): 여러 카메라의 프레임을 모아서 처리할 때

실행: uv run python scripts/bench_pose.py
출력: WORK_DIR/bench/pose_bench.csv (+ W&B 표)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

from msevents.config import load_paths
from msevents.experiment import init_run
from msevents.pose import (
    HAND_MASK,
    MATCHED_COCO_IDX,
    MATCHED_COCO_IDX_MIRRORED,
    gt_points_to_array,
    match_and_score,
    results_to_arrays,
)
from msevents.video import read_frames

MODELS = ("yolo26s-pose", "yolo26m-pose", "yolo26l-pose")
IMG_SIZES = (640, 960)
CONF = 0.1  # 낮게 두어 놓치는 사람을 줄인다 (추적 단계에서 점수로 다시 거른다)


def sample_frames(paths, clips_per_scenario: int, frames_per_clip: int, seed: int) -> list[dict]:
    """dev 분할에서 관절 정답이 있는 프레임을 뽑아 이미지와 정답을 함께 돌려준다."""
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")
    dev = splits[splits["split"] == "dev"].merge(
        clips[["clip_id", "video_relpath", "n_keypoint_frames"]], on="clip_id")
    dev = dev[dev["n_keypoint_frames"] > 0]

    samples = []
    for scenario, group in dev.groupby("scenario"):
        chosen = group.sample(n=min(clips_per_scenario, len(group)), random_state=seed)
        for row in tqdm(list(chosen.itertuples()), desc=f"프레임 뽑기 ({scenario})"):
            ann = json.loads((paths.annotations / f"{row.clip_id}.json").read_text(encoding="utf-8"))
            kp = ann["keypoints"]
            # 정답이 있는 프레임들 가운데 고르게 frames_per_clip장
            picks = sorted(set(np.linspace(0, len(kp["frames"]) - 1, frames_per_clip).round().astype(int)))
            gt = {kp["frames"][p]: gt_points_to_array(kp["points"][p]) for p in picks}
            images = read_frames(paths.data_root / row.video_relpath, list(gt))
            samples += [{"scenario": scenario, "image": img, "gt": gt[f]} for f, img in images.items()]
    return samples


def predict(model, images, imgsz):
    """추론 후 결과를 numpy로 옮긴다. (.cpu() 복사가 GPU 작업 완료를 기다리므로 시간 측정에도 그대로 쓴다)"""
    results = model.predict(images, imgsz=imgsz, conf=CONF, half=True, verbose=False)
    return [results_to_arrays(r) for r in results]


def measure_speed(model, images, imgsz) -> dict:
    """배치 1 지연 시간(ms)과 배치 16 처리량(장/초)을 잰다."""
    for _ in range(3):  # 워밍업: 첫 호출의 초기화 비용을 측정에서 뺀다
        predict(model, images[:16], imgsz)
    latency = []
    for img in images:
        start = time.perf_counter()
        predict(model, [img], imgsz)
        latency.append((time.perf_counter() - start) * 1000)
    n = len(images) // 16 * 16
    start = time.perf_counter()
    for i in range(0, n, 16):
        predict(model, images[i:i + 16], imgsz)
    fps = n / (time.perf_counter() - start)
    return {"lat_p50_ms": float(np.percentile(latency, 50)), "lat_p95_ms": float(np.percentile(latency, 95)),
            "fps_b16": fps}


def measure_accuracy(model, samples, imgsz) -> dict:
    """PCK@0.1을 전체, 시나리오별, 손 관절, 좌우 반전 짝짓기로 나눠 잰다."""
    scores, mirrored, scenarios = [], [], []
    for i in range(0, len(samples), 16):
        chunk = samples[i:i + 16]
        for s, (_, _, kpts) in zip(chunk, predict(model, [c["image"] for c in chunk], imgsz)):
            scores.append(match_and_score(s["gt"], kpts, MATCHED_COCO_IDX))
            mirrored.append(match_and_score(s["gt"], kpts, MATCHED_COCO_IDX_MIRRORED))
            scenarios.append(s["scenario"])
    scores, mirrored, scenarios = np.array(scores), np.array(mirrored), np.array(scenarios)
    out = {"pck": float(np.nanmean(scores)), "pck_hands": float(np.nanmean(scores[:, HAND_MASK])),
           "pck_mirrored": float(np.nanmean(mirrored))}
    for sc in np.unique(scenarios):
        out[f"pck_{sc}"] = float(np.nanmean(scores[scenarios == sc]))
    return out


def select(table: pd.DataFrame, tolerance: float = 0.01) -> pd.Series:
    """선정 규칙: PCK가 최고값 - tolerance 이상인 설정 중 처리량이 가장 높은 설정."""
    good = table[table["pck"] >= table["pck"].max() - tolerance]
    return good.sort_values("fps_b16", ascending=False).iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=30, help="시나리오별로 뽑을 dev 클립 수")
    parser.add_argument("--frames", type=int, default=6, help="클립마다 뽑을 프레임 수")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    paths = load_paths()
    paths.weights.mkdir(parents=True, exist_ok=True)
    paths.bench.mkdir(parents=True, exist_ok=True)
    samples = sample_frames(paths, args.clips, args.frames, args.seed)
    print(f"평가 프레임 {len(samples)}장 (시나리오별: {pd.Series([s['scenario'] for s in samples]).value_counts().to_dict()})")
    speed_images = [s["image"] for s in samples[:64]]

    rows = []
    for name in MODELS:
        model = YOLO(str(paths.weights / f"{name}.pt"))  # 파일이 없으면 공식 배포처에서 내려받는다
        for imgsz in IMG_SIZES:
            row = {"model": name, "imgsz": imgsz}
            row.update(measure_accuracy(model, samples, imgsz))
            row.update(measure_speed(model, speed_images, imgsz))
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
        del model
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    table.to_csv(paths.bench / "pose_bench.csv", index=False, lineterminator="\n")
    best = select(table)
    print("\n" + table.round(3).to_string(index=False))
    print(f"\n[선정] {best['model']} @ {best['imgsz']} (PCK {best['pck']:.3f}, 배치16 {best['fps_b16']:.1f}장/초)")

    import wandb

    run = init_run("pose_bench", config={**vars(args), "models": MODELS, "img_sizes": IMG_SIZES, "conf": CONF,
                                         "n_frames": len(samples), "gpu": torch.cuda.get_device_name(0)})
    run.log({"pose_bench": wandb.Table(dataframe=table)})
    run.summary.update({"selected_model": best["model"], "selected_imgsz": int(best["imgsz"])})
    run.finish()


if __name__ == "__main__":
    main()
