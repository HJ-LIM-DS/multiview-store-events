"""영상 프레임 읽기 도우미 (OpenCV).

이 데이터의 영상은 3fps, 1920x1080, 60초(약 180프레임)이고 라벨도 모든 프레임에 붙어 있다.
그래서 프레임을 건너뛰지 않고 전부 읽는 것을 기본으로 한다.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def read_frames(path: str | Path, indices: list[int], retries: int = 2) -> dict[int, np.ndarray]:
    """지정한 프레임 번호의 이미지(BGR)만 골라 {번호: 이미지}로 돌려준다.

    압축 영상은 앞 프레임을 알아야 뒤 프레임을 풀 수 있어서, 처음부터 순서대로 읽되
    필요 없는 프레임은 grab()만 하고(색 변환 생략) 넘어간다.

    읽기가 중간에 끊기면 처음부터 다시 읽어 못 읽은 프레임만 채운다(최대 retries번).
    실제로 WSL에서 Windows 드라이브(/mnt/...)의 영상을 여러 프로세스가 동시에 읽을 때, 같은 영상이
    한 번은 66번 프레임에서 끊기고 다시 읽으면 끝까지 읽힌 적이 있다.
    영상이 라벨보다 실제로 짧아 끝내 못 읽은 프레임은 결과에서 빠지므로, 부르는 쪽에서 빠진 번호를 확인한다.
    """
    wanted = set(indices)
    frames: dict[int, np.ndarray] = {}
    for _ in range(retries + 1):
        missing = wanted - frames.keys()
        if not missing:
            break
        frames.update(_read_once(path, missing))
    return frames


def _read_once(path: str | Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """영상을 처음부터 한 번 읽으며 wanted에 든 프레임을 모은다. 읽기가 끊기면 거기까지만 돌려준다."""
    frames: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for idx in range(max(wanted) + 1):
            if not cap.grab():
                break
            if idx in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    frames[idx] = frame
    finally:
        cap.release()
    return frames


def iter_batches(path: str | Path, batch_size: int = 16, prefetch: int = 4) -> Iterator[tuple[int, list[np.ndarray]]]:
    """영상을 처음부터 끝까지 읽어 (첫 프레임 번호, 이미지 batch_size장)을 차례로 내보낸다.

    디코딩(CPU)과 모델 추론(GPU)이 동시에 돌도록 디코딩은 별도 스레드에서 하고 큐로 넘긴다.
    OpenCV는 디코딩하는 동안 파이썬의 GIL을 풀어 주므로, 프로세스가 아닌 스레드로도 충분히 겹쳐 돌릴 수 있다.
    prefetch: 미리 읽어 둘 배치 수 (메모리 사용량과 대기 시간의 절충)
    """
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    done = object()  # 읽기가 끝났음을 알리는 표시

    def worker() -> None:
        cap = cv2.VideoCapture(str(path))
        start, batch = 0, []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                batch.append(frame)
                if len(batch) == batch_size:
                    q.put((start, batch))
                    start, batch = start + len(batch), []
            if batch:
                q.put((start, batch))
        finally:
            cap.release()
            q.put(done)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while (item := q.get()) is not done:
        yield item
    thread.join()
