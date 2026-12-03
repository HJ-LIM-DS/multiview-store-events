"""원본 데이터 폴더를 훑어 클립 목록표(DataFrame)를 만든다.

원본 폴더 구조 (AI Hub 배포 형식)
DATA_ROOT/
  Training/   01.원천데이터/<행동 폴더>/*.mp4,  02.라벨링데이터/<행동 폴더>/*.xml
  Validation/ (같은 구조)

영상과 라벨은 확장자를 뺀 파일명(clip_id)으로 짝을 짓는다.
경로는 DATA_ROOT 기준 상대 경로로 저장해서, 다른 컴퓨터에서도 목록표를 그대로 쓸 수 있게 한다.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .naming import parse_clip_name

OFFICIAL_SPLITS = ("Training", "Validation")


def _rel(path: Path | None, root: Path) -> str | None:
    return path.relative_to(root).as_posix() if path is not None else None


def scan_clips(data_root: Path) -> pd.DataFrame:
    """영상(mp4)과 라벨(xml)을 찾아 클립마다 한 행을 만든다."""
    rows = []
    for split in OFFICIAL_SPLITS:
        split_dir = data_root / split
        videos = {p.stem: p for p in split_dir.rglob("*.mp4")}
        labels = {p.stem: p for p in split_dir.rglob("*.xml")}
        for stem in sorted(videos.keys() | labels.keys()):
            name = parse_clip_name(stem)
            video, label = videos.get(stem), labels.get(stem)
            rows.append({
                "clip_id": stem,
                "scenario": name.scenario,
                "scenario_no": name.scenario_no,
                "store": name.store,
                "session": name.session,
                "camera": name.camera,
                "official_split": split,
                "video_relpath": _rel(video, data_root),
                "label_relpath": _rel(label, data_root),
                "video_bytes": video.stat().st_size if video is not None else None,
            })
    return pd.DataFrame(rows)
