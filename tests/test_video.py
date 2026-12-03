"""영상 프레임 읽기 테스트. 실제 영상 대신 가짜 VideoCapture로 '읽기가 중간에 끊기는 상황'을 만든다."""

import numpy as np
import pytest

pytest.importorskip("cv2")  # CI는 OpenCV(ml 그룹)를 설치하지 않으므로 건너뛴다

from msevents import video  # cv2가 있는지 확인한 뒤에 불러온다


def fake_capture(n_frames: int, fail_on_first_open_at: int | None = None):
    """길이 n_frames인 가짜 영상. 처음 열었을 때만 fail_on_first_open_at 번 프레임에서 읽기가 끊긴다."""
    state = {"opened": 0}

    class FakeCapture:
        def __init__(self, path):
            state["opened"] += 1
            self.first = state["opened"] == 1
            self.idx = -1

        def grab(self):
            self.idx += 1
            if self.first and self.idx == fail_on_first_open_at:
                return False
            return self.idx < n_frames

        def retrieve(self):
            return True, np.full((2, 2, 3), self.idx, np.uint8)  # 픽셀 값 = 프레임 번호

        def release(self):
            pass

    return FakeCapture, state


def test_read_frames_retries_after_interrupted_read(monkeypatch):
    capture, state = fake_capture(n_frames=6, fail_on_first_open_at=3)
    monkeypatch.setattr(video.cv2, "VideoCapture", capture)
    frames = video.read_frames("dummy.mp4", [1, 4, 5])
    assert sorted(frames) == [1, 4, 5]
    assert frames[4][0, 0, 0] == 4  # 다시 읽은 프레임이 제 번호의 이미지다
    assert state["opened"] == 2  # 첫 시도는 3번에서 끊겨 한 번 더 열었다


def test_read_frames_leaves_out_frames_past_the_end(monkeypatch):
    capture, state = fake_capture(n_frames=6)
    monkeypatch.setattr(video.cv2, "VideoCapture", capture)
    frames = video.read_frames("dummy.mp4", [2, 7], retries=2)
    assert sorted(frames) == [2]  # 7번은 영상 밖이라 빠진다 (부르는 쪽이 확인)
    assert state["opened"] == 3  # 처음 1번 + 다시 읽기 2번
