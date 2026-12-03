"""보조기구 탐지기 학습 데이터(YOLO 형식)를 만들 때 쓰는 함수들.

YOLO 라벨 형식: 이미지마다 같은 이름의 .txt 파일, 한 줄에 물체 하나
    <클래스 번호> <중심 x> <중심 y> <폭> <높이>    (모두 이미지 크기로 나눈 0~1 사이 값)

지팡이 copy-paste 보강
    고정 CCTV는 같은 카메라라면 배경이 거의 같다. 그래서 한 프레임의 "지팡이 + 사용자" 영역을
    같은 시점의 다른 프레임에 '같은 위치 그대로' 붙이면 원근·크기·조명이 자연스럽게 맞는다.
    붙이는 자리에 이미 사람이나 보조기구가 있으면 가려서 라벨이 틀려지므로 그런 자리는 피한다.
    다만 촬영 시각이 다르면 그림자·밝기가 달라 붙인 사각형의 테두리가 보일 수 있다. 탐지기가 이 테두리를
    지팡이의 단서로 외우지 않도록, 경계 처리 방식을 두 가지(알파 블렌딩, Poisson 블렌딩)로 섞어 쓴다.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

AID_CLASSES = ("wheelchair", "crutches", "cane")
CLASS_ID = {name: i for i, name in enumerate(AID_CLASSES)}

Box = tuple[float, float, float, float]  # (x1, y1, x2, y2) 픽셀 좌표


def boxes_by_frame(tracks: list[dict]) -> dict[int, list[tuple[str, Box]]]:
    """트랙 목록(라벨 JSON의 aids 또는 people)을 {프레임 번호: [(라벨, 박스), ...]} 로 바꾼다.

    people 트랙에는 label 키가 없어서 "person"으로 채운다.
    """
    out: dict[int, list[tuple[str, Box]]] = defaultdict(list)
    for track in tracks:
        label = track.get("label", "person")
        for frame, box in zip(track["frames"], track["boxes"]):
            out[frame].append((label, tuple(float(v) for v in box)))
    return dict(out)


def labeled_frames(ann: dict) -> set[int]:
    """라벨(사람 또는 보조기구 박스)이 하나라도 있는 프레임 번호들.

    이동약자 클립은 프레임의 약 40%에 라벨이 전혀 없고, 그중에는 보조기구가 보이는데 라벨이 빠진 프레임도 있다.
    그래서 라벨 없는 프레임은 '보조기구 없음'으로 믿을 수 없다. 학습·평가 이미지는 이 집합 안에서만 고른다.
    """
    return {int(f) for kind in ("people", "aids") for track in ann[kind] for f in track["frames"]}


def clip_box(box: Box, width: int, height: int) -> Box:
    """박스를 이미지 안쪽으로 자른다."""
    x1, y1, x2, y2 = box
    return (min(max(x1, 0.0), width), min(max(y1, 0.0), height),
            min(max(x2, 0.0), width), min(max(y2, 0.0), height))


def to_yolo_lines(objects: list[tuple[int, Box]], width: int, height: int, min_size: float = 2.0) -> list[str]:
    """(클래스 번호, 박스) 목록을 YOLO 라벨 줄로 바꾼다.

    화면 밖으로 나간 부분은 잘라 내고, 잘린 뒤 폭이나 높이가 min_size 픽셀보다 작으면 버린다.
    """
    lines = []
    for cls, box in objects:
        x1, y1, x2, y2 = clip_box(box, width, height)
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: Box, b: Box) -> float:
    """두 박스가 겹치는 넓이."""
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def contains(outer: Box, inner: Box) -> bool:
    """inner 박스가 outer 박스 안에 완전히 들어가는지."""
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def patch_region(aid_box: Box, persons: list[Box], width: int, height: int, margin: float = 8.0) -> Box:
    """붙여 넣을 영역 = 보조기구 박스 + 그 보조기구와 가장 많이 겹치는 사람(사용자) 박스, 둘레에 margin 여백.

    지팡이만 떼어 붙이면 허공에 떠 있는 막대가 되므로 사용자까지 함께 옮긴다.
    겹치는 사람이 없으면 보조기구 박스만 쓴다.
    """
    best = max(persons, key=lambda p: intersection(aid_box, p), default=None)
    region = aid_box
    if best is not None and intersection(aid_box, best) > 0:
        region = (min(aid_box[0], best[0]), min(aid_box[1], best[1]),
                  max(aid_box[2], best[2]), max(aid_box[3], best[3]))
    x1, y1, x2, y2 = region
    return clip_box((x1 - margin, y1 - margin, x2 + margin, y2 + margin), width, height)


def is_free(region: Box, occupied: list[Box], margin: float = 4.0) -> bool:
    """region(여백 포함)이 이미 있는 물체(사람·보조기구) 어느 것과도 겹치지 않으면 True."""
    x1, y1, x2, y2 = region
    grown = (x1 - margin, y1 - margin, x2 + margin, y2 + margin)
    return all(intersection(grown, box) == 0 for box in occupied)


def paste(dst: np.ndarray, src: np.ndarray, region: Box, feather: int = 6) -> np.ndarray:
    """src 이미지의 region 영역을 dst 이미지의 같은 위치에 붙인 새 이미지를 돌려준다.

    경계선이 티 나지 않도록 가장자리 feather 픽셀 폭에서는 두 이미지를 점점 섞는다(알파 블렌딩).
    가중치(alpha)는 영역 가운데에서 1, 테두리로 갈수록 0에 가까워진다.
    """
    x1, y1, x2, y2 = (round(float(v)) for v in region)  # round(파이썬 float)는 int를 돌려준다
    h, w = y2 - y1, x2 - x1
    out = dst.copy()
    if h <= 0 or w <= 0:
        return out
    # 각 행·열이 가장 가까운 테두리에서 몇 픽셀 떨어졌는지 -> feather로 나눠 0~1로 자른다
    ramp_y = np.minimum(np.arange(h) + 1, np.arange(h)[::-1] + 1) / feather
    ramp_x = np.minimum(np.arange(w) + 1, np.arange(w)[::-1] + 1) / feather
    alpha = np.clip(np.minimum.outer(ramp_y, ramp_x), 0.0, 1.0)[..., None]
    blended = alpha * src[y1:y2, x1:x2] + (1.0 - alpha) * dst[y1:y2, x1:x2]
    out[y1:y2, x1:x2] = np.round(blended).astype(dst.dtype)
    return out


def poisson_paste(dst: np.ndarray, src: np.ndarray, region: Box) -> np.ndarray:
    """src의 region 영역을 dst의 같은 위치에 Poisson 블렌딩(OpenCV seamlessClone)으로 붙인다.

    Poisson 블렌딩은 픽셀 값 대신 '이웃 픽셀과의 차이(그래디언트)'를 src에서 가져오고,
    영역 테두리의 값은 dst에 맞춘 뒤 그 사이를 방정식으로 채운다. 그래서 두 프레임의 밝기·그림자가 달라도
    테두리에서 값이 끊기지 않는다. 대신 붙인 사람의 전체 밝기가 주변에 맞춰 조금 바뀔 수 있다.
    """
    import cv2  # 무거운 의존성(ml 그룹)이라 이 함수를 쓸 때만 불러온다

    h, w = dst.shape[:2]
    x1, y1, x2, y2 = (round(float(v)) for v in region)
    # OpenCV는 이미지 가장자리 1픽셀을 경계 조건으로 쓰지 못하므로, 영역을 가장자리에서 1픽셀 안쪽으로 줄인다
    x1, y1, x2, y2 = max(x1, 1), max(y1, 1), min(x2, w - 1), min(y2, h - 1)
    if x2 - x1 < 16 or y2 - y1 < 16:  # 너무 작으면 방정식을 풀 내부가 거의 없으므로 알파 블렌딩으로 대신한다
        return paste(dst, src, region)
    mask = np.zeros((h, w), np.uint8)
    mask[y1:y2, x1:x2] = 255
    # 마스크 사각형의 중심을 넘기면 OpenCV가 src와 같은 위치(왼쪽 위 = (x1, y1))에 붙인다
    center = (x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2)
    return cv2.seamlessClone(src, dst, mask, center, cv2.NORMAL_CLONE)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """정규화 상관계수(NCC): 두 흑백 이미지가 얼마나 닮았는지 -1~1로 나타낸다. 1에 가까울수록 같은 장면."""
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())
