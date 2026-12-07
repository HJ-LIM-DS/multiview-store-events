"""Triton 서빙 경로의 전처리·후처리(numpy만 씀)와 gRPC 클라이언트.

모델 입력은 RGB uint8 NCHW이고 정규화는 엔진 안에서 한다(scripts/export_onnx.py).
- 레터박스: Ultralytics LetterBox(가운데 정렬, 회색 114로 채움)와 같은 계산이라 캐시를 만들 때와 같은 입력이 된다.
- YOLO26 출력: (300, 6) [x1, y1, x2, y2, 점수, 클래스], 포즈는 뒤에 관절 17x3 (300, 57). NMS가 필요 없다.
  점수 기준으로 거르고 레터박스 좌표를 원본 프레임 좌표로 되돌린다(Ultralytics scale_boxes와 같은 계산).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

POSE_HW = (384, 640)
AID_HW = (544, 960)
OSNET_HW = (256, 128)


@dataclass
class Letterbox:
    image: np.ndarray  # RGB uint8 (3, H, W)
    ratio: float  # 원본 -> 입력 배율
    pad: tuple[int, int]  # 왼쪽, 위쪽에 채운 픽셀 수


def letterbox(image_bgr: np.ndarray, hw: tuple[int, int]) -> Letterbox:
    """원본 BGR 프레임을 비율을 지켜 줄이고, 모자란 부분을 위아래(또는 좌우) 반씩 회색으로 채운다."""
    h0, w0 = image_bgr.shape[:2]
    H, W = hw
    r = min(H / h0, W / w0)
    nw, nh = round(w0 * r), round(h0 * r)
    dw, dh = (W - nw) / 2, (H - nh) / 2
    img = image_bgr if (nw, nh) == (w0, h0) else cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return Letterbox(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)), r, (left, top))


def to_original(xy: np.ndarray, lb: Letterbox, shape: tuple[int, int]) -> np.ndarray:
    """입력 좌표 (..., 2k) [x, y, x, y, ...]를 원본 프레임 좌표로 되돌리고 프레임 안으로 자른다."""
    out = xy.astype(np.float32).copy()
    out[..., 0::2] = np.clip((out[..., 0::2] - lb.pad[0]) / lb.ratio, 0, shape[1])
    out[..., 1::2] = np.clip((out[..., 1::2] - lb.pad[1]) / lb.ratio, 0, shape[0])
    return out


def decode_detections(raw: np.ndarray, lb: Letterbox, shape: tuple[int, int], conf: float) -> dict:
    """탐지기 출력 (300, 6) -> {"box" (N, 4), "score" (N,), "cls" (N,)} 원본 좌표, 점수 내림차순."""
    keep = raw[:, 4] >= conf
    det = raw[keep]
    det = det[np.argsort(-det[:, 4], kind="stable")]
    return {"box": to_original(det[:, :4], lb, shape), "score": det[:, 4].astype(np.float32),
            "cls": det[:, 5].astype(np.int8)}


def decode_pose(raw: np.ndarray, lb: Letterbox, shape: tuple[int, int], conf: float) -> dict:
    """포즈 출력 (300, 57) -> {"box" (N, 4), "score" (N,), "kpt" (N, 17, 3)} 원본 좌표, 점수 내림차순.

    관절 좌표는 Ultralytics와 같이 프레임 밖으로 나가도 자르지 않고, 레터박스만 되돌린다.
    """
    keep = raw[:, 4] >= conf
    det = raw[keep]
    det = det[np.argsort(-det[:, 4], kind="stable")]
    kpt = det[:, 6:].reshape(-1, 17, 3).astype(np.float32).copy()
    kpt[..., 0] = (kpt[..., 0] - lb.pad[0]) / lb.ratio
    kpt[..., 1] = (kpt[..., 1] - lb.pad[1]) / lb.ratio
    return {"box": to_original(det[:, :4], lb, shape), "score": det[:, 4].astype(np.float32), "kpt": kpt}


def osnet_inputs(image_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """사람 박스들을 잘라 OSNet 입력 (N, 3, 256, 128) RGB uint8로 만든다(msevents.embedders와 같은 자르기·늘리기)."""
    from msevents.embedders import crop_boxes  # torch를 쓰는 모듈이라 필요할 때만 가져온다

    h, w = OSNET_HW
    crops = crop_boxes(image_bgr, boxes)
    if not crops:
        return np.zeros((0, 3, h, w), dtype=np.uint8)
    return np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1) for c in crops])


class TritonModels:
    """동기 gRPC 클라이언트: 캐시 만들기·정확도 확인용. (속도 측정은 scripts/bench_triton.py의 비동기 클라이언트)"""

    def __init__(self, url: str = "localhost:8001", aid_model: str = "aid"):
        import tritonclient.grpc as grpcclient

        self._grpc = grpcclient
        self.client = grpcclient.InferenceServerClient(url)
        self.aid_model = aid_model

    def _infer(self, model: str, batch: np.ndarray, output: str) -> np.ndarray:
        inp = self._grpc.InferInput("images", list(batch.shape), "UINT8")
        inp.set_data_from_numpy(np.ascontiguousarray(batch))
        res = self.client.infer(model, [inp], outputs=[self._grpc.InferRequestedOutput(output)])
        return res.as_numpy(output)

    def pose(self, batch: np.ndarray) -> np.ndarray:
        return self._infer("pose", batch, "output0")

    def aid(self, batch: np.ndarray) -> np.ndarray:
        return self._infer(self.aid_model, batch, "output0")

    def osnet(self, batch: np.ndarray, max_batch: int = 128) -> np.ndarray:
        if len(batch) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        return np.concatenate([self._infer("osnet", batch[i:i + max_batch], "embeddings")
                               for i in range(0, len(batch), max_batch)])
