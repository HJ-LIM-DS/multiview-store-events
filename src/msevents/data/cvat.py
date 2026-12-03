"""CVAT 'video' 형식 XML 라벨을 읽어 클립 단위의 정리된 딕셔너리로 바꾼다.

CVAT는 라벨을 트랙(track) 단위로 저장한다. 트랙 하나는 "한 물체가 시간에 따라 움직인 기록"이고,
프레임마다 box(사각형) 또는 points(점) 모양이 하나씩 붙는다.

주의할 점
- outside="1"인 모양은 "이 프레임부터 물체가 화면에서 사라졌다"는 표시일 뿐 실제 위치가 아니다.
  그래서 outside="0"인 모양만 쓴다.
- 이 데이터의 키포인트(관절)는 관절마다 별도의 points 트랙으로 저장되어 있다.
  예: "Right hand" 트랙, "Center head" 트랙 ... -> 프레임 기준으로 다시 모아야 한다.
- 흡연 시작/끝은 smoke_start, smoke_end 라벨의 박스가 딱 한 프레임에만 찍혀 있는 형태다.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# 이동약자 시나리오의 사람 라벨과 보조기구 라벨
PERSON_LABEL = "weak pedestrian"
AID_LABELS = ("wheelchair", "crutches", "cane")
SMOKE_START, SMOKE_END = "smoke_start", "smoke_end"

# 흡연자 관절 17개. 원본 라벨 이름(공백 정리 후)을 순서대로 고정해 배열 인덱스로 쓴다.
# COCO 키포인트와 이름·위치가 다르다(예: Center head, Spine naval). 평가 때 따로 대응표를 쓴다.
JOINTS = (
    "Pelvis", "Left hip", "Left knee", "Left foot", "Right hip", "Right knee", "Right foot",
    "Spine naval", "Spine chest", "Neck base", "Center head",
    "Right shoulder", "Right elbow", "Right hand", "Left shoulder", "Left elbow", "Left hand",
)


def normalize_label(name: str) -> str:
    """원본 라벨의 공백을 정리한다. 'Right  hip'처럼 공백이 두 칸인 라벨이 있다."""
    return " ".join(name.split())


@dataclass
class Track:
    """CVAT 트랙 하나 (보이는 프레임만 담는다)."""

    track_id: int
    label: str
    kind: str  # "box" 또는 "points"
    frames: list[int] = field(default_factory=list)
    coords: list[list[float]] = field(default_factory=list)  # box: [x1,y1,x2,y2], points: [x,y]
    attrs: dict[str, str] = field(default_factory=dict)  # 트랙에 붙은 속성(ID, 성별, 연령대 등)


def parse_tracks(root: ET.Element) -> list[Track]:
    """XML 루트에서 트랙 목록을 읽는다."""
    tracks: list[Track] = []
    for t in root.iter("track"):
        tr = Track(track_id=int(t.get("id")), label=normalize_label(t.get("label", "")), kind="")
        for shape in t:
            if shape.tag not in ("box", "points"):
                continue
            tr.kind = shape.tag
            # 속성은 프레임마다 반복 저장되어 있다. 값이 있는 첫 값을 트랙 속성으로 쓴다.
            for a in shape.findall("attribute"):
                name = a.get("name")
                if name and a.text and name not in tr.attrs:
                    tr.attrs[name] = a.text.strip()
            if shape.get("outside") != "0":
                continue
            tr.frames.append(int(shape.get("frame")))
            if shape.tag == "box":
                tr.coords.append([float(shape.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
            else:
                x, y = shape.get("points").split(";")[0].split(",")
                tr.coords.append([float(x), float(y)])
        if tr.frames:
            tracks.append(tr)
    return tracks


def read_meta(root: ET.Element) -> dict:
    """클립 길이(프레임 수)와 원본 해상도를 읽는다."""
    task = root.find("meta/task")
    size = int(task.findtext("size")) if task is not None and task.findtext("size") else None
    width = height = None
    orig = root.find("meta/task/original_size")
    if orig is not None:
        width, height = int(orig.findtext("width")), int(orig.findtext("height"))
    return {"n_frames": size, "width": width, "height": height}


def _pair_smoking_events(starts: list[int], ends: list[int]) -> list[dict]:
    """시작 프레임과 끝 프레임을 시간 순서대로 짝지어 이벤트 목록을 만든다."""
    events = []
    for s, e in zip(sorted(starts), sorted(ends)):
        events.append({"start": s, "end": e})
    return events


def build_clip_annotation(clip_id: str, root: ET.Element) -> dict:
    """XML 하나를 이 프로젝트의 통일된 클립 라벨 형식으로 바꾼다.

    반환 형식 (JSON으로 그대로 저장할 수 있게 기본 자료형만 쓴다)
    {
      "clip_id", "n_frames", "width", "height",
      "people":   [{"track_id", "identity", "frames", "boxes", "attrs"}],   # 교통약자(라벨된 사람)
      "aids":     [{"track_id", "label", "frames", "boxes"}],               # 보조기구
      "smoking":  [{"start", "end"}],                                       # 흡연 이벤트(보통 1개)
      "smoker_attrs": {...},
      "keypoints": {"joints": [...], "frames": [...], "points": [[[x, y] 또는 null, ...17], ...]}
    }
    """
    meta = read_meta(root)
    tracks = parse_tracks(root)

    people, aids, starts, ends = [], [], [], []
    smoker_attrs: dict[str, str] = {}
    joint_tracks: dict[str, Track] = {}
    for tr in tracks:
        if tr.label == PERSON_LABEL and tr.kind == "box":
            people.append({
                "track_id": tr.track_id,
                "identity": tr.attrs.get("ID"),
                "frames": tr.frames,
                "boxes": tr.coords,
                "attrs": {k: v for k, v in tr.attrs.items() if k != "ID"},
            })
        elif tr.label in AID_LABELS and tr.kind == "box":
            aids.append({"track_id": tr.track_id, "label": tr.label, "frames": tr.frames, "boxes": tr.coords})
        elif tr.label == SMOKE_START:
            starts.append(min(tr.frames))
            smoker_attrs.update({k: v for k, v in tr.attrs.items() if k != "ID"})
        elif tr.label == SMOKE_END:
            ends.append(min(tr.frames))
        elif tr.label in JOINTS and tr.kind == "points":
            # 관절 하나에 트랙이 여러 개일 수도 있으니 합친다 (흡연자는 1명이라 겹치지 않는다).
            if tr.label in joint_tracks:
                joint_tracks[tr.label].frames += tr.frames
                joint_tracks[tr.label].coords += tr.coords
            else:
                joint_tracks[tr.label] = tr

    keypoints = None
    if joint_tracks:
        # 관절별 트랙을 "프레임 -> 관절 17개 좌표" 형태로 다시 모은다.
        by_frame: dict[int, list] = {}
        for j_idx, name in enumerate(JOINTS):
            tr = joint_tracks.get(name)
            if tr is None:
                continue
            for f, xy in zip(tr.frames, tr.coords):
                by_frame.setdefault(f, [None] * len(JOINTS))[j_idx] = xy
        frames = sorted(by_frame)
        keypoints = {"joints": list(JOINTS), "frames": frames, "points": [by_frame[f] for f in frames]}

    return {
        "clip_id": clip_id,
        **meta,
        "people": people,
        "aids": aids,
        "smoking": _pair_smoking_events(starts, ends),
        "smoker_attrs": smoker_attrs,
        "keypoints": keypoints,
    }


def load_clip_annotation(xml_path: str | Path) -> dict:
    """XML 파일 경로를 받아 통일된 클립 라벨을 돌려준다."""
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    return build_clip_annotation(xml_path.stem, root)
