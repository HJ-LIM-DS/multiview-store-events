"""출입구 구역: 카메라 화면 위의 다각형과, 점이 그 안에 있는지 판단하는 함수.

출입구 구역은 사람이 손으로 그리지 않고 train·dev의 정답 트랙에서 만든다(scripts/build_entrance_zones.py).
- 클립이 시작된 뒤에 처음 화면에 나타난 정답 사람의 위치 = "들어온 곳" 후보
- 클립이 끝나기 전에 화면에서 사라진 마지막 위치 = "나간 곳" 후보
- 들어온 곳들이 한곳에 몰려 있고, 나간 곳도 그 근처에 충분히 있으면 그 자리를 출입구로 본다.
  (진열대 뒤에서 나타나는 자리는 들어온 곳 후보는 많아도 나간 곳은 적어서 걸러진다)
같은 지점의 카메라는 위치가 고정되어 있어서, 한 번 만든 구역을 그 카메라의 모든 클립에 쓴다.
test(공식 Validation)는 구역을 만들 때 쓰지 않는다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """점이 다각형 안에 있는지 판단한다 (반직선 교차 횟수 방법).

    점에서 오른쪽으로 수평선을 그었을 때 다각형 변과 만나는 횟수가 홀수면 안쪽이다.
    """
    x, y = float(point[0]), float(point[1])
    poly = np.asarray(polygon, dtype=float)
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y):  # 이 변이 점의 높이를 가로지를 때만 교차 가능
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def in_any_zone(point: np.ndarray, zones: list[np.ndarray]) -> bool:
    return any(point_in_polygon(point, z) for z in zones)


def box_center(box: np.ndarray) -> np.ndarray:
    """박스 [x1,y1,x2,y2]의 중심. 진열대에 가려 박스 아래쪽이 잘리는 경우가 많아 발 위치 대신 중심을 쓴다."""
    box = np.asarray(box, dtype=float)
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def cluster_points(points: np.ndarray, max_dist: float) -> list[np.ndarray]:
    """거리가 max_dist 이하인 점끼리 이어서 덩어리로 묶는다(단일 연결 군집). 각 덩어리의 점 번호 배열을 돌려준다."""
    n = len(points)
    parent = list(range(n))

    def find(i: int) -> int:  # 유니온-파인드: 같은 덩어리의 대표 번호 찾기
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        d = np.linalg.norm(points - points[i], axis=1)
        for j in np.flatnonzero(d <= max_dist):
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.array(g) for g in groups.values()]


def rectangle(points: np.ndarray, margin: float) -> np.ndarray:
    """점들을 모두 감싸는 사각형을 margin만큼 넓힌 다각형 (4, 2)."""
    x1, y1 = points.min(axis=0) - margin
    x2, y2 = points.max(axis=0) + margin
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)


def find_entrances(entry_points: np.ndarray, exit_points: np.ndarray, cluster_dist: float, margin: float,
                   min_entry_share: float, min_exit_share: float) -> tuple[list[np.ndarray], list[dict]]:
    """한 카메라의 '들어온 곳'·'나간 곳' 점들로 출입구 구역을 찾는다.

    반환: (구역 다각형 목록, 후보 덩어리별 통계 목록)
    """
    zones, candidates = [], []
    if len(entry_points) == 0:
        return zones, candidates
    for idx in cluster_points(entry_points, cluster_dist):
        entry_share = len(idx) / len(entry_points)
        if entry_share < min_entry_share:
            continue
        zone = rectangle(entry_points[idx], margin)
        n_exit = sum(point_in_polygon(p, zone) for p in exit_points)
        exit_share = n_exit / len(exit_points) if len(exit_points) else 0.0
        candidates.append({"entry_share": round(entry_share, 3), "exit_share": round(exit_share, 3),
                           "accepted": exit_share >= min_exit_share})
        if exit_share >= min_exit_share:
            zones.append(zone)
    return zones, candidates


def load_zones(path: Path) -> dict[str, list[np.ndarray]]:
    """구역 파일을 읽어 {"지점/카메라": [다각형, ...]}로 돌려준다. 출입구가 안 보이는 카메라는 빈 목록이다."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {view: [np.asarray(z, dtype=float) for z in info["zones"]] for view, info in data["views"].items()}
