"""보조기구(휠체어·목발·지팡이) 탐지기 학습 데이터를 YOLO 형식으로 만든다.

구성 (분할은 index/splits.csv를 그대로 따른다: train -> train, dev -> val, test -> test)
- 이동약자 클립: 6프레임(2초)마다 1장. 단, 지팡이가 나오는 train 클립은 2프레임마다 1장으로 촘촘히 뽑는다.
  이때 라벨(사람·보조기구 박스)이 하나도 없는 프레임은 뺀다. 이동약자 프레임의 약 40%가 그런 프레임인데,
  그중에는 보조기구가 보이는데 라벨이 빠진 프레임이 섞여 있다. 이런 프레임을 '보조기구 없음'으로 넣으면
  학습에서는 보이는 보조기구를 무시하도록 배우고, 평가에서는 맞게 찾은 것이 오탐으로 잡힌다.
- 흡연 클립: 클립마다 2장. 보조기구가 없는 배경(음성) 이미지로 넣어 오탐을 줄인다.
- 지팡이 보강 (train에만 적용. 이후 모든 비교 실험이 이 데이터를 똑같이 쓴다)
  1) 오버샘플링: 지팡이가 있는 이미지를 학습 목록에 CANE_REPEAT번 넣는다.
  2) copy-paste: 지팡이 사용자 영역을 같은 고정 시점(배경 NCC로 판정)인 다른 세션 프레임의 같은 위치에 붙인다.
     붙일 자리는 라벨된 물체와 포즈 모델이 찾은 사람(라벨 없는 직원·손님 포함)을 모두 피한다.
     경계 처리는 알파 블렌딩과 Poisson 블렌딩을 반씩 섞는다.

먼저 실행해 둘 것: scripts/cache_pose.py (copy-paste 자리 고르기에 포즈 캐시의 사람 박스를 쓴다)
출력: WORK_DIR/datasets/aids_v2/
  images/{train,val,test}/*.jpg, labels/{train,val,test}/*.txt
  train.txt, val.txt, test.txt (이미지 목록), data.yaml, info.json, preview/ (copy-paste 예시)
실행: uv run python scripts/build_aid_dataset.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from msevents.config import load_paths
from msevents.data.aid_dataset import (
    AID_CLASSES,
    CLASS_ID,
    boxes_by_frame,
    contains,
    is_free,
    labeled_frames,
    ncc,
    paste,
    patch_region,
    poisson_paste,
    to_yolo_lines,
)
from msevents.pose import load_pose_cache
from msevents.video import read_frames

NAME = "aids_v2"
STRIDE = 6  # 이동약자 클립: 6프레임(3fps 기준 2초)마다 1장
CANE_STRIDE = 2  # 지팡이가 나오는 train 클립은 2프레임마다 1장
NEG_PER_CLIP = 2  # 흡연 클립에서 뽑는 음성 이미지 수
CANE_REPEAT = 2  # 지팡이 이미지를 학습 목록에 넣는 횟수
N_PASTE = 1500  # copy-paste로 만들 이미지 수
VIEW_NCC = 0.8  # 배경 NCC가 이 값 이상이면 같은 고정 시점으로 본다
POSE_CACHE = "yolo26m-pose_640"  # copy-paste 자리 고르기에 쓸 포즈 캐시 (WORK_DIR/pose/ 아래 폴더 이름)
PERSON_SCORE = 0.3  # 이 점수 이상인 사람 검출은 '이미 사람이 있는 자리'로 본다 (낮게 잡아 넉넉히 피한다)
POISSON_RATIO = 0.5  # copy-paste 중 Poisson 블렌딩으로 붙이는 비율 (나머지는 알파 블렌딩)
JPEG_QUALITY = 92
SEED = 0
OUT_SPLIT = {"train": "train", "dev": "val", "test": "test"}


def plan_jobs(paths, root: Path) -> tuple[list[dict], Counter]:
    """클립마다 뽑을 프레임 번호와 저장 위치를 정한다. (작업 목록, 분할별 '라벨 없어 뺀 프레임 수')를 돌려준다."""
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")
    df = splits[splits["split"] != "excluded"].merge(
        clips[["clip_id", "video_relpath", "n_frames", "aid_labels"]], on="clip_id")
    rng = np.random.default_rng(SEED)
    jobs, dropped = [], Counter()
    for row in df.sort_values("clip_id").itertuples():
        ann_path = paths.annotations / f"{row.clip_id}.json"
        if row.scenario == "smoking":
            frames = sorted(int(f) for f in rng.choice(row.n_frames, size=NEG_PER_CLIP, replace=False))
        else:
            dense = row.split == "train" and "cane" in str(row.aid_labels)
            candidates = range(0, row.n_frames, CANE_STRIDE if dense else STRIDE)
            labeled = labeled_frames(json.loads(ann_path.read_text(encoding="utf-8")))
            frames = [f for f in candidates if f in labeled]  # 라벨 없는 프레임은 믿을 수 없어 뺀다
            dropped[OUT_SPLIT[row.split]] += len(candidates) - len(frames)
        jobs.append({"clip_id": row.clip_id, "scenario": row.scenario, "split": OUT_SPLIT[row.split],
                     "video": str(paths.data_root / row.video_relpath),
                     "ann": str(ann_path), "frames": frames, "root": str(root)})
    return jobs, dropped


def detected_people(paths, clip_id: str) -> dict[int, list[tuple[float, float, float, float]]]:
    """포즈 캐시에서 점수 PERSON_SCORE 이상인 사람 박스를 {프레임: [박스, ...]}로 읽는다.

    라벨에는 교통약자 1명만 있으므로, 직원·손님처럼 라벨 없는 사람의 위치는 포즈 모델 결과로 알아낸다.
    """
    cache = load_pose_cache(paths.pose_cache / POSE_CACHE / f"{clip_id}.npz")  # 없으면 오류: 포즈 캐시를 먼저 만든다
    keep = cache["score"] >= PERSON_SCORE
    out: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for frame, box in zip(cache["frame"][keep], cache["box"][keep]):
        out[int(frame)].append(tuple(float(v) for v in box))
    return out


def extract_clip(job: dict) -> tuple[list[dict], list[int]]:
    """클립 하나에서 정한 프레임을 JPEG로 저장하고 YOLO 라벨을 쓴다.

    (이미지별 기록, 영상에서 끝내 읽지 못한 프레임 번호)를 돌려준다.
    """
    root = Path(job["root"])
    ann = json.loads(Path(job["ann"]).read_text(encoding="utf-8"))
    aids = boxes_by_frame(ann["aids"])
    images = read_frames(job["video"], job["frames"])
    unreadable = sorted(set(job["frames"]) - images.keys())
    records = []
    for frame, img in sorted(images.items()):
        name = f"{job['clip_id']}_{frame:04d}"
        h, w = img.shape[:2]
        objects = [(CLASS_ID[label], box) for label, box in aids.get(frame, [])]
        lines = to_yolo_lines(objects, w, h)
        cv2.imwrite(str(root / "images" / job["split"] / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        (root / "labels" / job["split"] / f"{name}.txt").write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
        records.append({"name": name, "clip_id": job["clip_id"], "frame": frame, "split": job["split"],
                        "scenario": job["scenario"], "classes": [int(x.split()[0]) for x in lines]})
    return records, unreadable


def background(root: Path, split: str, names: list[str], size=(192, 108)) -> np.ndarray:
    """클립의 여러 프레임을 픽셀별 중앙값으로 합쳐, 움직이는 사람이 지워진 배경(작은 흑백 이미지)을 만든다."""
    small = []
    for name in names[:: max(1, len(names) // 10)][:10]:
        img = cv2.imread(str(root / "images" / split / f"{name}.jpg"), cv2.IMREAD_GRAYSCALE)
        small.append(cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32))
    return np.median(np.stack(small), axis=0)


def copy_paste(paths, root: Path, records: list[dict]) -> tuple[list[str], dict]:
    """지팡이 copy-paste 이미지를 만들고 (이미지 이름 목록, 통계)를 돌려준다."""
    rng = np.random.default_rng(SEED)
    cane = CLASS_ID["cane"]
    train = [r for r in records if r["split"] == "train" and r["scenario"] == "mobility"]
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for r in train:
        by_clip[r["clip_id"]].append(r)
    session = {c: "_".join(c.split("_")[4:8]) for c in by_clip}  # 파일명에서 지점_날짜_시각 = 세션 키
    anns = {c: json.loads((paths.annotations / f"{c}.json").read_text(encoding="utf-8")) for c in by_clip}

    # 1) 클립별 배경과 같은 시점 후보 (지팡이 클립 -> 다른 세션의 같은 시점 클립들)
    cane_clips = sorted({r["clip_id"] for r in train if cane in r["classes"]})
    bg = {c: background(root, "train", [r["name"] for r in rs]) for c, rs in tqdm(by_clip.items(), desc="배경")}
    same_view = {}
    for c in cane_clips:
        scores = {d: ncc(bg[c], bg[d]) for d in by_clip if session[d] != session[c]}
        same_view[c] = sorted(d for d, s in scores.items() if s >= VIEW_NCC)

    # 2) 붙여 넣을 원본 사례: 지팡이 박스마다 (클립, 프레임, 영역, 영역 안에 완전히 든 보조기구들)
    sources = []
    for c in cane_clips:
        if not same_view[c]:
            continue
        aids, people = boxes_by_frame(anns[c]["aids"]), boxes_by_frame(anns[c]["people"])
        for r in by_clip[c]:
            persons = [b for _, b in people.get(r["frame"], [])]
            for label, box in aids.get(r["frame"], []):
                if label != "cane":
                    continue
                region = patch_region(box, persons, anns[c]["width"], anns[c]["height"])
                inside = [(CLASS_ID[lb], b) for lb, b in aids[r["frame"]] if contains(region, b)]
                sources.append({"clip": c, "name": r["name"], "region": region, "objects": inside})

    # 3) 무작위로 원본 사례와 같은 시점의 대상 프레임을 골라, 비어 있는 자리일 때만 붙인다
    made, tries, n_poisson = [], 0, 0
    people_cache: dict[str, dict] = {}  # 대상 클립별 포즈 모델 사람 박스 (처음 쓸 때 읽는다)
    preview_dir = root / "preview"
    preview_dir.mkdir(exist_ok=True)
    while len(made) < N_PASTE and tries < N_PASTE * 20 and sources:
        tries += 1
        src = sources[rng.integers(len(sources))]
        dst_clip = same_view[src["clip"]][rng.integers(len(same_view[src["clip"]]))]
        dst = by_clip[dst_clip][rng.integers(len(by_clip[dst_clip]))]
        if dst_clip not in people_cache:
            people_cache[dst_clip] = detected_people(paths, dst_clip)
        occupied = [b for _, b in boxes_by_frame(anns[dst_clip]["aids"]).get(dst["frame"], [])]
        occupied += [b for _, b in boxes_by_frame(anns[dst_clip]["people"]).get(dst["frame"], [])]
        occupied += people_cache[dst_clip].get(dst["frame"], [])
        if not is_free(src["region"], occupied):
            continue
        src_img = cv2.imread(str(root / "images" / "train" / f"{src['name']}.jpg"))
        dst_img = cv2.imread(str(root / "images" / "train" / f"{dst['name']}.jpg"))
        use_poisson = rng.random() < POISSON_RATIO
        n_poisson += use_poisson
        out = (poisson_paste if use_poisson else paste)(dst_img, src_img, src["region"])
        name = f"cp{len(made):04d}_{dst['name']}"
        h, w = out.shape[:2]
        dst_lines = (root / "labels" / "train" / f"{dst['name']}.txt").read_text(encoding="utf-8")
        new_lines = to_yolo_lines(src["objects"], w, h)
        cv2.imwrite(str(root / "images" / "train" / f"{name}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        (root / "labels" / "train" / f"{name}.txt").write_text(dst_lines + "".join(f"{x}\n" for x in new_lines),
                                                               encoding="utf-8")
        if len(made) < 12:  # 눈으로 확인할 예시: [원본 | 대상 | 결과] 를 가로로 이어 붙여 저장
            x1, y1, x2, y2 = (int(v) for v in src["region"])
            pad = 60
            crop = (slice(max(0, y1 - pad), y2 + pad), slice(max(0, x1 - pad), x2 + pad))
            panel = np.concatenate([src_img[crop], dst_img[crop], out[crop]], axis=1)
            cv2.imwrite(str(preview_dir / f"{name}_{'poisson' if use_poisson else 'alpha'}.jpg"), panel)
        made.append(name)
    stats = {"n_cane_clips": len(cane_clips), "n_sources": len(sources), "n_pasted": len(made), "tries": tries,
             "n_poisson": n_poisson, "same_view": {c: len(v) for c, v in same_view.items()}}
    return made, stats


def main() -> None:
    paths = load_paths()
    root = paths.datasets / NAME
    for kind in ("images", "labels"):
        for split in OUT_SPLIT.values():
            (root / kind / split).mkdir(parents=True, exist_ok=True)

    jobs, dropped = plan_jobs(paths, root)
    # spawn: 새 파이썬 프로세스로 작업자를 띄운다. fork는 OpenCV 내부 스레드와 엉켜 멈추는 경우가 있다.
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        results = list(tqdm(pool.map(extract_clip, jobs, chunksize=4), total=len(jobs), desc="프레임 추출"))
    records = [r for rs, _ in results for r in rs]
    # 다시 읽기까지 했는데도 못 읽은 프레임: 영상이 라벨보다 실제로 짧은 경우. 조용히 넘기지 않고 기록한다.
    unreadable = {job["clip_id"]: miss for job, (_, miss) in zip(jobs, results) if miss}
    if unreadable:
        print(f"[경고] 영상에서 읽지 못한 프레임: 클립 {len(unreadable)}개, {sum(map(len, unreadable.values()))}장")

    pasted, cp_stats = copy_paste(paths, root, records)

    # 이미지 목록 파일. "./images/..." 처럼 쓰면 Ultralytics가 목록 파일 위치 기준으로 경로를 푼다.
    def entry(split: str, name: str) -> str:
        return f"./images/{split}/{name}.jpg"

    cane = CLASS_ID["cane"]
    lists = {split: [entry(split, r["name"]) for r in records if r["split"] == split] for split in OUT_SPLIT.values()}
    cane_imgs = [entry("train", r["name"]) for r in records if r["split"] == "train" and cane in r["classes"]]
    lists["train"] += cane_imgs * (CANE_REPEAT - 1) + [entry("train", n) for n in pasted]
    for split, items in lists.items():
        (root / f"{split}.txt").write_text("".join(f"{x}\n" for x in items), encoding="utf-8")

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(AID_CLASSES))
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n{names}\n", encoding="utf-8")

    # 통계: 분할별 이미지 수, 음성 이미지 수, 클래스별 물체 수 (copy-paste·반복 전 원본 기준)
    info = {"params": {"stride": STRIDE, "cane_stride": CANE_STRIDE, "neg_per_clip": NEG_PER_CLIP,
                       "cane_repeat": CANE_REPEAT, "n_paste": N_PASTE, "view_ncc": VIEW_NCC,
                       "pose_cache": POSE_CACHE, "person_score": PERSON_SCORE, "poisson_ratio": POISSON_RATIO,
                       "seed": SEED},
            "dropped_unlabeled_frames": dict(dropped), "unreadable_frames": unreadable,
            "copy_paste": cp_stats, "list_sizes": {s: len(v) for s, v in lists.items()}, "splits": {}}
    for split in OUT_SPLIT.values():
        rs = [r for r in records if r["split"] == split]
        counts = Counter(c for r in rs for c in r["classes"])
        info["splits"][split] = {"images": len(rs), "negatives": sum(not r["classes"] for r in rs),
                                 "objects": {AID_CLASSES[c]: counts.get(c, 0) for c in range(len(AID_CLASSES))},
                                 "images_with": {AID_CLASSES[c]: sum(c in r["classes"] for r in rs)
                                                 for c in range(len(AID_CLASSES))}}
    (root / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
