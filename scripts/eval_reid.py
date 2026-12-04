"""외형 임베딩 모델 비교(H2): dev 정답 인물을 같은 세션의 다른 시점·재등장 모습에서 찾는 검색 mAP.

규칙(docs/preregistration.md 7.3): '전체' mAP가 높은 모델을 고르고, 차이가 0.01 미만이면 더 빠른 모델을 고른다.

탐지마다 정답 인물(1) / 다른 사람(0) / 모름(-1)을 정한다(msevents.reid).
- 이동약자 클립: 정답 교통약자 박스와 IoU 0.5 이상이면 1, 정답이 있는 프레임에서 IoU 0.1 미만이면 0.
- 흡연 클립: 흡연 구간의 정답 머리 점을 담은 박스가 하나뿐이면 그 박스가 1, 담지 않은 박스는 0.
질의는 정답 인물 탐지 가운데 1초(3프레임)에 하나. 같은 카메라·같은 구간(끊기지 않고 보인 동안)의 정답 탐지는
너무 쉬워서 갤러리에서 뺀다.

실행: uv run python scripts/eval_reid.py --models osnet dinov2
출력: results/h2_embedding_dev.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import gt_head_points
from msevents.pose import load_pose_cache
from msevents.reid import appearance_segments, detection_labels_boxes, detection_labels_heads, retrieval_map
from msevents.track_eval import gt_person_boxes

QUERY_EVERY = 3  # 질의는 1초에 하나


def clip_labels(ann: dict, scenario: str, frames: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """클립 하나의 탐지별 (정답 인물 라벨, 보인 구간 번호)."""
    if scenario == "mobility":
        gt = gt_person_boxes(ann["people"])
        return detection_labels_boxes(frames, boxes, gt), appearance_segments(list(gt), frames)
    heads = gt_head_points(ann)
    return detection_labels_heads(frames, boxes, heads), appearance_segments(list(heads), frames)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["osnet", "dinov2"])
    parser.add_argument("--pose", default="yolo26m-pose_640")
    args = parser.parse_args()

    paths = load_paths()
    splits = pd.read_csv(paths.index / "splits.csv")
    dev = splits[splits["split"] == "dev"]
    results = {}
    for model in args.models:
        sums = {"all": [0.0, 0], "cross": [0.0, 0], "reappear": [0.0, 0]}
        n_pos = n_neg = 0
        for session, group in tqdm(list(dev.groupby("session")), desc=model):
            parts = []
            for row in group.itertuples():
                pose = load_pose_cache(paths.pose_cache / args.pose / f"{row.clip_id}.npz")
                ann = json.loads((paths.annotations / f"{row.clip_id}.json").read_text(encoding="utf-8"))
                with np.load(paths.work_dir / "emb" / model / f"{row.clip_id}.npz") as data:
                    emb = data["emb"].astype(np.float32)
                frames = pose["frame"].astype(int)
                label, segment = clip_labels(ann, row.scenario, frames, pose["box"])
                parts.append((emb, label, np.full(len(frames), row.camera), segment, frames % QUERY_EVERY == 0))
            emb, label, view, segment, query = (np.concatenate(x) for x in zip(*parts))
            n_pos += int((label == 1).sum())
            n_neg += int((label == 0).sum())
            for kind, (ap_sum, n) in retrieval_map(emb, label, view, segment, query).items():
                sums[kind][0] += ap_sum
                sums[kind][1] += n
        info_path = paths.work_dir / "emb" / model / "run_info_dev.json"
        speed = json.loads(info_path.read_text(encoding="utf-8"))["crops_per_s"] if info_path.exists() else None
        results[model] = {**{f"map_{k}": (s / n if n else float("nan")) for k, (s, n) in sums.items()},
                          **{f"n_query_{k}": n for k, (_, n) in sums.items()},
                          "n_positive_detections": n_pos, "n_other_detections": n_neg, "crops_per_s": speed}
        r = results[model]
        print(f"{model}: mAP 전체 {r['map_all']:.3f} (질의 {r['n_query_all']}), 다른 시점 {r['map_cross']:.3f}, "
              f"재등장 {r['map_reappear']:.3f}, 초당 크롭 {speed}")

    decision = {"models": results}
    if len(results) == 2:
        (a, ra), (b, rb) = results.items()
        if abs(ra["map_all"] - rb["map_all"]) >= 0.01:
            chosen = a if ra["map_all"] > rb["map_all"] else b
            reason = "전체 mAP가 0.01 이상 높다"
        else:
            chosen = a if (ra["crops_per_s"] or 0) >= (rb["crops_per_s"] or 0) else b
            reason = "전체 mAP 차이가 0.01 미만이라 더 빠른 쪽"
        decision.update(chosen=chosen, reason=reason)
        print(f"선택: {chosen} ({reason})")
    out = REPO_ROOT / "results" / "h2_embedding_dev.json"
    out.write_text(json.dumps(decision, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
