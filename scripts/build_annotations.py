"""원본 XML 라벨을 클립별 JSON으로 바꾸고, 클립 목록표와 분할표를 만든다.

실행:  uv run python scripts/build_annotations.py

출력 (.env의 WORK_DIR 아래)
- annotations/<clip_id>.json : 클립별 통일 라벨 (msevents.data.cvat.build_clip_annotation 형식)
- index/clips.csv            : 클립 목록 (메타데이터 + 라벨 요약)
- index/splits.csv           : 분할 결과 (train / dev / test / excluded)
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from msevents.config import load_paths
from msevents.data.cvat import load_clip_annotation
from msevents.data.index import scan_clips
from msevents.data.splits import assign_splits


def convert_one(job: tuple[str, str]) -> dict:
    """XML 하나를 JSON으로 저장하고, 목록표에 붙일 요약 정보를 돌려준다."""
    xml_path, out_path = job
    ann = load_clip_annotation(xml_path)
    Path(out_path).write_text(json.dumps(ann, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {
        "clip_id": ann["clip_id"],
        "n_frames": ann["n_frames"],
        "n_person_tracks": len(ann["people"]),
        "aid_labels": "|".join(sorted({a["label"] for a in ann["aids"]})),
        "n_smoking_events": len(ann["smoking"]),
        "smoking_start": ann["smoking"][0]["start"] if ann["smoking"] else None,
        "smoking_end": ann["smoking"][-1]["end"] if ann["smoking"] else None,
        "n_keypoint_frames": len(ann["keypoints"]["frames"]) if ann["keypoints"] else 0,
        "smoker_gender": ann["smoker_attrs"].get("gender"),
        "smoker_age": ann["smoker_attrs"].get("age group"),
    }


def main() -> None:
    paths = load_paths()
    paths.annotations.mkdir(parents=True, exist_ok=True)
    paths.index.mkdir(parents=True, exist_ok=True)

    clips = scan_clips(paths.data_root)
    missing = clips[clips["video_relpath"].isna() | clips["label_relpath"].isna()]
    if len(missing):
        print(f"[경고] 영상 또는 라벨이 없는 클립 {len(missing)}개:", missing["clip_id"].tolist()[:5])
    clips = clips.dropna(subset=["video_relpath", "label_relpath"]).reset_index(drop=True)

    jobs = [(str(paths.data_root / rel), str(paths.annotations / f"{cid}.json"))
            for cid, rel in zip(clips["clip_id"], clips["label_relpath"])]
    with ProcessPoolExecutor(max_workers=8) as pool:
        summaries = list(tqdm(pool.map(convert_one, jobs, chunksize=8), total=len(jobs), desc="XML -> JSON"))
    clips = clips.merge(pd.DataFrame(summaries), on="clip_id", how="left")

    # 두 번 이상 흡연 이벤트가 있는 클립은 드물어서 눈으로 확인할 수 있게 출력해 둔다.
    multi = clips[clips["n_smoking_events"] > 1]
    if len(multi):
        print(f"[참고] 흡연 이벤트가 2개 이상인 클립 {len(multi)}개:", multi["clip_id"].tolist())

    # 지팡이 라벨이 있는 이동약자 세션 -> dev로 보내지 않는다
    mob = clips[clips["scenario"] == "mobility"]
    cane_sessions = set(mob.loc[mob["aid_labels"].str.contains("cane", na=False), "session"])
    splits = assign_splits(clips, cane_sessions=cane_sessions)

    # lineterminator="\n": Windows에서 실행해도 줄바꿈을 LF로 고정해, OS와 상관없이 같은 파일이 나오게 한다.
    clips.to_csv(paths.index / "clips.csv", index=False, encoding="utf-8", lineterminator="\n")
    splits[["clip_id", "scenario", "session", "camera", "official_split", "split", "exclude_reason"]].to_csv(
        paths.index / "splits.csv", index=False, encoding="utf-8", lineterminator="\n")

    # 요약 출력: 시나리오 x 분할별 클립 수와 세션 수
    print("\n[분할 요약] 클립 수 / 세션 수")
    summary = splits.groupby(["scenario", "split"]).agg(clips=("clip_id", "count"), sessions=("session", "nunique"))
    print(summary.to_string())
    print("\n[제외 사유]")
    print(splits.loc[splits["split"] == "excluded", "exclude_reason"].value_counts().to_string())
    print(f"\n지팡이 세션(dev 제외 대상): {sorted(cane_sessions)}")


if __name__ == "__main__":
    main()
