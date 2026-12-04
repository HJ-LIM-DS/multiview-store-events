"""외형 임베딩 모델(H2): 사람 크롭 이미지 -> 길이 1 벡터. GPU 추론용이라 torch가 필요하다.

두 모델을 미세조정 없이 비교한다(docs/preregistration.md 7.3).
- osnet: OSNet-AIN x1.0. 사람 재식별(re-ID) 전용으로 학습한 작은 모델(가중치 220만 개). 입력 256x128.
  가중치는 원저자 저장소의 MSMT17 전체 학습본(다른 데이터셋으로 옮겨도 잘 되도록 만든 버전)이다.
- dinov2: DINOv2 ViT-S/14. 사람 재식별용이 아닌 범용 자기지도 학습 모델(가중치 2,100만 개). 입력 224x112(14의 배수).
  CLS 토큰을 임베딩으로 쓴다.
둘 다 ImageNet 평균·표준편차로 정규화한 RGB를 받는다.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OSNET_WEIGHTS = "reid/osnet_ain_x1_0_msmt17.pth"  # WORK_DIR/weights/ 아래


def load_osnet(path: Path) -> torch.nn.Module:
    """OSNet-AIN에 학습된 가중치를 싣는다. 분류층(학습 데이터의 사람 ID 수만큼 출력)은 쓰지 않으므로 버린다."""
    from msevents.third_party.osnet_ain import osnet_ain_x1_0

    model = osnet_ain_x1_0()
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {k.removeprefix("module."): v for k, v in state.items() if "classifier" not in k}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "classifier" not in k]
    assert not missing and not unexpected, f"OSNet 가중치가 맞지 않는다: 빠짐 {missing[:5]}, 남음 {unexpected[:5]}"
    return model


class Embedder:
    """crops(RGB uint8 이미지 목록, 크기 제각각) -> (개수, D) float32, 행마다 길이 1."""

    def __init__(self, name: str, weights_dir: Path, device: str = "cuda"):
        self.name, self.device = name, device
        if name == "osnet":
            self.model, self.size = load_osnet(weights_dir / OSNET_WEIGHTS), (256, 128)
        elif name == "dinov2":
            # torch hub: 원저자 저장소 코드와 가중치를 처음 한 번 내려받아 캐시한다
            self.model, self.size = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True), (224, 112)
        else:
            raise ValueError(name)
        self.model.eval().to(device)

    def _prep(self, crop: np.ndarray) -> np.ndarray:
        h, w = self.size
        x = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return ((x - MEAN) / STD).transpose(2, 0, 1)

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 1), dtype=np.float32)
        x = torch.from_numpy(np.stack([self._prep(c) for c in crops])).to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            v = self.model(x)
        v = v.float()
        return torch.nn.functional.normalize(v, dim=1).cpu().numpy()


def crop_boxes(image_bgr: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """BGR 프레임에서 박스(x1, y1, x2, y2)들을 잘라 RGB로 돌려준다. 영상 밖은 잘라내고, 너무 작으면 2픽셀로 맞춘다."""
    h, w = image_bgr.shape[:2]
    out = []
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float):
        x1, x2 = int(np.clip(x1, 0, w - 2)), int(np.clip(np.ceil(x2), 0, w))
        y1, y2 = int(np.clip(y1, 0, h - 2)), int(np.clip(np.ceil(y2), 0, h))
        crop = image_bgr[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]
        out.append(np.ascontiguousarray(crop[:, :, ::-1]))
    return out
