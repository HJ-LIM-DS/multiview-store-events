"""Triton 서빙 경로(TensorRT FP16)로 dev 클립을 다시 추론해 PyTorch 캐시와 같은 형식으로 저장하고 비교한다(7.6 정확도 확인).

같은 형식이라 run_pipeline.py에 --pose/--aids/--emb 이름만 바꿔 넣으면 같은 판정·평가를 돌릴 수 있다.
- 포즈: WORK_DIR/pose/<이름>_pose/ (점수 0.1 이상, 포즈 캐시와 같은 기준)
- 보조기구: WORK_DIR/aid/<이름>_aid/ (점수 0.05 이상, cache_aid.py와 같은 기준)
- 임베딩: WORK_DIR/emb/<이름>_osnet/ (위 포즈 탐지마다 한 줄)

--compare: 프레임마다 Triton 탐지와 PyTorch 캐시 탐지를 IoU로 짝지어 일치 정도를 잰다.
  포즈·보조기구는 점수 0.25 이상(파이프라인이 쓰는 보조기구 기준)끼리 IoU 0.5 이상으로 짝짓는다.
  임베딩은 짝지은 포즈 탐지끼리 코사인 유사도를 잰다(같은 사람 박스라 1에 가까워야 한다).

실행: uv run python scripts/cache_triton.py --name triton --compare
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from msevents.config import load_paths
from msevents.pose import load_pose_cache, save_pose_cache
from msevents.triton import (
    AID_HW,
    POSE_HW,
    TritonModels,
    decode_detections,
    decode_pose,
    letterbox,
    osnet_inputs,
)
from msevents.video import iter_batches


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(a: np.ndarray, b: np.ndarray, thr: float = 0.5) -> list[tuple[int, int, float]]:
    """IoU가 큰 짝부터 하나씩 묶는다. (a 번호, b 번호, IoU)"""
    iou = box_iou(a, b)
    pairs = []
    while iou.size and iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        pairs.append((int(i), int(j), float(iou[i, j])))
        iou[i, :], iou[:, j] = -1, -1
    return pairs


def cache_clip(models: TritonModels, video, batch: int) -> tuple[list, dict, np.ndarray]:
    per_frame, aid, emb = [], {"frame": [], "box": [], "score": [], "cls": []}, []
    for first, images in iter_batches(video, batch):
        shape = images[0].shape[:2]
        pose_lb = [letterbox(im, POSE_HW) for im in images]
        aid_lb = [letterbox(im, AID_HW) for im in images]
        pose_raw = models.pose(np.stack([lb.image for lb in pose_lb]))
        aid_raw = models.aid(np.stack([lb.image for lb in aid_lb]))
        for i, im in enumerate(images):
            p = decode_pose(pose_raw[i], pose_lb[i], shape, conf=0.1)
            per_frame.append((p["box"], p["score"], p["kpt"]))
            emb.append(models.osnet(osnet_inputs(im, p["box"])))
            d = decode_detections(aid_raw[i], aid_lb[i], shape, conf=0.05)
            aid["frame"].append(np.full(len(d["box"]), first + i, dtype=np.int32))
            for k in ("box", "score", "cls"):
                aid[k].append(d[k])
    aid = {k: np.concatenate(v) for k, v in aid.items()}
    aid["n_frames"] = np.int32(len(per_frame))
    return per_frame, aid, np.concatenate(emb).astype(np.float16)


def compare_clip(paths, clip_id: str, name: str, ref_pose: str, ref_aid: str, ref_emb: str) -> dict:
    out = {"pose_ref": 0, "pose_new": 0, "pose_match": 0, "pose_iou": [], "kpt_px": [], "aid_ref": 0, "aid_new": 0,
           "aid_match": 0, "aid_iou": [], "aid_score_diff": [], "emb_cos": []}
    rp = load_pose_cache(paths.pose_cache / ref_pose / f"{clip_id}.npz")
    tp = load_pose_cache(paths.pose_cache / f"{name}_pose" / f"{clip_id}.npz")
    re_ = np.load(paths.work_dir / "emb" / ref_emb / f"{clip_id}.npz")["emb"].astype(np.float32)
    te = np.load(paths.work_dir / "emb" / f"{name}_osnet" / f"{clip_id}.npz")["emb"].astype(np.float32)
    ra = np.load(paths.work_dir / "aid" / ref_aid / f"{clip_id}.npz")
    ta = np.load(paths.work_dir / "aid" / f"{name}_aid" / f"{clip_id}.npz")
    for f in range(int(rp["n_frames"])):
        ri = np.flatnonzero((rp["frame"] == f) & (rp["score"] >= 0.25))
        ti = np.flatnonzero((tp["frame"] == f) & (tp["score"] >= 0.25))
        out["pose_ref"] += len(ri)
        out["pose_new"] += len(ti)
        for i, j, iou in greedy_match(rp["box"][ri], tp["box"][ti]):
            out["pose_match"] += 1
            out["pose_iou"].append(iou)
            a, b = rp["kpt"][ri[i]], tp["kpt"][ti[j]]
            vis = (a[:, 2] >= 0.5) & (b[:, 2] >= 0.5)
            if vis.any():
                out["kpt_px"].append(float(np.linalg.norm(a[vis, :2] - b[vis, :2], axis=1).mean()))
            out["emb_cos"].append(float(re_[ri[i]] @ te[ti[j]]))
        ri = np.flatnonzero((ra["frame"] == f) & (ra["score"] >= 0.25))
        ti = np.flatnonzero((ta["frame"] == f) & (ta["score"] >= 0.25))
        out["aid_ref"] += len(ri)
        out["aid_new"] += len(ti)
        for i, j, iou in greedy_match(ra["box"][ri], ta["box"][ti]):
            if ra["cls"][ri[i]] == ta["cls"][ti[j]]:
                out["aid_match"] += 1
                out["aid_iou"].append(iou)
                out["aid_score_diff"].append(float(abs(ra["score"][ri[i]] - ta["score"][ti[j]])))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="triton", help="캐시 이름 앞부분")
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--ref-pose", default="yolo26m-pose_640")
    parser.add_argument("--ref-aid", default="aid_p2strip_s960")
    parser.add_argument("--ref-emb", default="osnet")
    args = parser.parse_args()

    paths = load_paths()
    dirs = {"pose": paths.pose_cache / f"{args.name}_pose", "aid": paths.work_dir / "aid" / f"{args.name}_aid",
            "emb": paths.work_dir / "emb" / f"{args.name}_osnet"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "video_relpath"]]
    todo = splits[splits["split"] == "dev"].merge(clips, on="clip_id").sort_values("clip_id")
    models = TritonModels(args.url)
    for row in tqdm(list(todo.itertuples()), desc="triton cache", mininterval=10):
        if (dirs["emb"] / f"{row.clip_id}.npz").exists():
            continue
        per_frame, aid, emb = cache_clip(models, paths.data_root / row.video_relpath, args.batch)
        save_pose_cache(dirs["pose"] / f"{row.clip_id}.npz", per_frame)
        np.savez_compressed(dirs["aid"] / f"{row.clip_id}.npz", **aid)
        np.savez_compressed(dirs["emb"] / f"{row.clip_id}.npz", emb=emb)  # 마지막에 써서 '끝난 클립' 표시로 쓴다
    if not args.compare:
        return

    total: dict = {}
    for clip_id in tqdm(todo["clip_id"], desc="compare", mininterval=10):
        for k, v in compare_clip(paths, clip_id, args.name, args.ref_pose, args.ref_aid, args.ref_emb).items():
            total[k] = total.get(k, 0 if isinstance(v, int) else []) + v
    summary = {
        "clips": len(todo),
        "pose": {"ref": total["pose_ref"], "triton": total["pose_new"], "matched": total["pose_match"],
                 "recall": total["pose_match"] / max(total["pose_ref"], 1),
                 "precision": total["pose_match"] / max(total["pose_new"], 1),
                 "mean_iou": float(np.mean(total["pose_iou"])), "kpt_px_median": float(np.median(total["kpt_px"]))},
        "aid": {"ref": total["aid_ref"], "triton": total["aid_new"], "matched": total["aid_match"],
                "recall": total["aid_match"] / max(total["aid_ref"], 1),
                "precision": total["aid_match"] / max(total["aid_new"], 1),
                "mean_iou": float(np.mean(total["aid_iou"])) if total["aid_iou"] else None,
                "score_diff_median": float(np.median(total["aid_score_diff"])) if total["aid_score_diff"] else None},
        "emb": {"cos_mean": float(np.mean(total["emb_cos"])), "cos_p01": float(np.percentile(total["emb_cos"], 1))},
    }
    out = paths.work_dir / "serving" / f"compare_{args.name}.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
