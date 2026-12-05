"""흡연 검증기(H5)에 넣을 후보와 크롭 위치를 고른다. 포즈 캐시와 파이프라인 결과만 쓰고, GPU와 영상은 쓰지 않는다.

두 가지 모드
- dev/test (--pred): 파이프라인 결과에 규칙 판정기(smoke_source=rule)를 적용해 나온 흡연 후보마다
  msevents.verify.select_crop으로 크롭(시점·프레임·박스)을 고른다. 전역 ID(H2)가 있으면 같은 사람의 다른 시점도 본다.
  --smoke-source learned: 최종 시스템의 학습형 후보(트랙의 smoke_score, 기준값은 --rules 파일)로 같은 일을 한다.
  최종 시스템은 이 후보를 검증하지 않고 알림 문장만 VLM으로 만든다(scripts/score_vlm.py --alerts).
- train (--split train): 소형 분류기 학습용. train 클립의 모든 트랙에서 손이 입 근처로 들어간 프레임(규칙 판정기의
  '접근', msevents.smoking.approach_frames)마다 같은 방식(±2초 안 손목-코가 가장 가까운 프레임의 얼굴·손 크롭)으로
  자기 시점 크롭을 만든다. train에는 전역 ID가 없어 시점 고르기만 빠진다. 정답은 msevents.smoke_seq.frame_labels를
  크롭 프레임에 적용한 값(1 흡연, 0 음성)이고, -1(시작 직전 2초, 끝난 뒤, 누구인지 모름)은 뺀다.

실행
  uv run python scripts/verify_candidates.py --pred dev_final --rules configs/rules/final.yaml
  uv run python scripts/verify_candidates.py --split train --rules configs/rules/final.yaml
  uv run python scripts/verify_candidates.py --pred dev_final --rules configs/rules/final.yaml --smoke-source learned
출력: WORK_DIR/verify/<pred(learned면 뒤에 _learned) 또는 train>/candidates.csv
  후보 한 줄: clip_id, session, scenario, camera, track, frame(후보 시각), crop_id, crop_clip, crop_track, crop_frame,
  x1, y1, x2, y2(크롭 박스, 원본 해상도 픽셀), crop_area, n_views, [label(train)]
  crop_id가 같은 후보는 같은 크롭을 쓴다(검증기는 크롭마다 한 번만 돌린다).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from eval_events import load_items
from tqdm import tqdm

from msevents.bytetrack import track_clip
from msevents.config import load_paths
from msevents.pipeline import DEFAULT_TRACKER, load_rules, make_alarms
from msevents.pose import load_pose_cache
from msevents.smoke_seq import frame_labels
from msevents.smoking import approach_frames, hand_mouth_signal
from msevents.verify import best_frame, box_area, face_hand_box, select_crop


def crop_id(clip_id: str, track: int, frame: int) -> str:
    return f"{clip_id}__t{track}__f{frame}"


def crop_row(sel: dict) -> dict:
    x1, y1, x2, y2 = sel["crop_box"]
    return {"crop_id": crop_id(sel["crop_clip"], sel["crop_track"], sel["crop_frame"]), "crop_clip": sel["crop_clip"],
            "crop_track": sel["crop_track"], "crop_frame": sel["crop_frame"], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "crop_area": round(sel["crop_area"], 1), "n_views": sel.get("n_views", 1)}


def session_candidates(preds: list[dict], rules: dict, paths, pose_name: str) -> list[dict]:
    """세션 하나(여러 시점)의 흡연 후보와 크롭 위치."""
    poses = {p["clip_id"]: load_pose_cache(paths.pose_cache / pose_name / f"{p['clip_id']}.npz") for p in preds}
    rows = []
    for pred in preds:
        image_size = (int(pred["width"]), int(pred["height"]))
        for a in make_alarms(pred, rules):
            if a["type"] != "smoking":
                continue
            sel = select_crop(preds, pred["clip_id"], a["track"], a["frame"], poses, image_size)
            rows.append({"clip_id": pred["clip_id"], "session": pred["session"], "scenario": pred["scenario"],
                         "camera": pred["camera"], "track": a["track"], "frame": a["frame"], **crop_row(sel)})
    return rows


def train_candidates(row: dict, rules: dict, paths, pose_name: str) -> list[dict]:
    """train 클립 하나의 모든 '손-입 접근'에서 만든 자기 시점 크롭과 정답."""
    pose = load_pose_cache(paths.pose_cache / pose_name / f"{row['clip_id']}.npz")
    ann = json.loads((paths.annotations / f"{row['clip_id']}.json").read_text(encoding="utf-8"))
    n_frames, image_size = int(pose["n_frames"]), (int(ann["width"]), int(ann["height"]))
    ids = track_clip(pose["frame"], pose["box"], pose["score"], n_frames, **DEFAULT_TRACKER)
    signal = hand_mouth_signal(pose["kpt"])
    out = []
    for tid in np.unique(ids[ids >= 0]):
        idx = np.flatnonzero(ids == tid)
        idx = idx[np.argsort(pose["frame"][idx], kind="stable")]
        frames = pose["frame"][idx].astype(int)
        series = np.full(n_frames, np.nan)
        series[frames] = signal[idx]
        labels = frame_labels(frames, pose["box"][idx], ann, row["scenario"], n_frames)
        hm = [None if np.isnan(v) else float(v) for v in signal[idx]]
        for a in approach_frames(series, rules["smoke_near"], rules["smoke_far"]):
            f = best_frame(frames.tolist(), hm, a)
            label = int(labels[f])
            if label < 0:
                continue
            i = idx[frames.tolist().index(f)]
            box = face_hand_box(pose["kpt"][i], pose["box"][i], image_size)
            sel = {"crop_clip": row["clip_id"], "crop_track": int(tid), "crop_frame": int(f),
                   "crop_box": np.round(box, 1).tolist(), "crop_area": box_area(box)}
            out.append({"clip_id": row["clip_id"], "session": row["session"], "scenario": row["scenario"],
                        "camera": row["camera"], "track": int(tid), "frame": int(a), **crop_row(sel), "label": label})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default=None, help="WORK_DIR/pred/ 아래 dev 또는 test 결과 폴더 이름")
    parser.add_argument("--split", default=None, choices=["train"], help="train: 소형 분류기 학습용 크롭")
    parser.add_argument("--rules", required=True, help="흡연 규칙 수치를 담은 규칙 파일(최종 시스템과 같은 파일)")
    parser.add_argument("--pose", default="yolo26m-pose_640")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    parser.add_argument("--smoke-source", default="rule", choices=["rule", "learned"],
                        help="rule: H5 후보(규칙 판정기), learned: 최종 시스템 후보(알림 문장용)")
    args = parser.parse_args()
    if args.split and args.smoke_source != "rule":
        raise SystemExit("train 크롭은 규칙 판정기의 손-입 접근으로만 만든다.")
    if (args.pred is None) == (args.split is None):
        raise SystemExit("--pred 와 --split train 중 하나만 준다.")

    paths = load_paths()
    if args.pred:
        run_info = json.loads((paths.work_dir / "pred" / args.pred / "run_info.json").read_text(encoding="utf-8"))
        if run_info["split"] == "test" and not args.allow_test:
            raise SystemExit("test 결과는 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")
    rules = {**load_rules(args.rules), "smoke_source": args.smoke_source, "verify_threshold": None}
    name = args.split or args.pred + ("_learned" if args.smoke_source == "learned" else "")
    out_dir = paths.work_dir / "verify" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if args.pred:
        sessions: dict[str, list[dict]] = {}
        for item in load_items(paths, args.pred):
            pred = item["pred"]
            pred.update(width=item["ann"]["width"], height=item["ann"]["height"])
            sessions.setdefault(pred["session"], []).append(pred)
        work = partial(session_candidates, rules=rules, paths=paths, pose_name=args.pose)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for part in tqdm(pool.map(work, list(sessions.values())), total=len(sessions), desc=f"candidates {name}"):
                rows += part
    else:
        splits = pd.read_csv(paths.index / "splits.csv")
        todo = splits[splits["split"] == "train"].to_dict("records")
        work = partial(train_candidates, rules=rules, paths=paths, pose_name=args.pose)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for part in tqdm(pool.map(work, todo, chunksize=4), total=len(todo), desc="candidates train"):
                rows += part

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "candidates.csv", index=False, lineterminator="\n")
    info = {"pred": args.pred, "split": args.split, "rules_file": args.rules, "pose": args.pose,
            "rules": {k: rules[k] for k in ("smoke_source", "smoke_near", "smoke_far", "smoke_window", "smoke_k",
                                            "smoke_threshold")},
            "n_candidates": len(table), "n_crops": int(table["crop_id"].nunique()) if len(table) else 0}
    if args.pred and len(table):
        info["crop_from_other_view"] = int((table["crop_clip"] != table["clip_id"]).sum())
    if args.split and len(table):
        info["labels"] = {str(k): int(v) for k, v in table["label"].value_counts().items()}
    (out_dir / "candidates_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
