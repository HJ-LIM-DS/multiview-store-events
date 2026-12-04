"""학습형 흡연 판정기(H6) 모델: 최근 40초(120프레임) 창의 트랙 특징 -> "지금 흡연 중인가" 점수(로짓).

두 구조를 비교한다(docs/preregistration.md 7.4). 둘 다 창 하나를 받아 창의 마지막 프레임에 대한 점수 하나를 낸다.
- ConvNet(1D-CNN): 시간축 합성곱을 팽창(dilation) 1, 2, 4, 8, 16으로 쌓아 넓은 시간 범위를 본다. 마지막 프레임 근처의
  특징과 창 전체의 평균·최댓값을 이어 붙여 점수를 낸다. "손을 입에 여러 번 가져간 적이 있는가"처럼 시간축의 반복을
  잡는 데 유리하다고 보았다.
- GRUNet: 프레임을 순서대로 읽는 순환 신경망. 마지막 은닉 상태로 점수를 낸다.

규칙 판정기와 달리 손-입 거리 하나가 아니라 관절 전체를 보므로, 손을 얼굴에 대는 다른 동작(통화, 얼굴 만지기)과
담배를 드는 자세를 구분할 수 있는지가 관심사다. 모델은 작다(약 5만 개 이하의 가중치). H1 학습이 GPU를 쓰는 동안
CPU에서 학습한다.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from msevents.smoke_seq import N_FEATURES

WINDOW = 120


class ConvNet(nn.Module):
    def __init__(self, n_in: int = N_FEATURES, ch: int = 48, dilations=(1, 2, 4, 8, 16), dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(ch, ch, 3, dilation=d, padding=d), nn.BatchNorm1d(ch), nn.ReLU(),
                          nn.Dropout(dropout))
            for d in dilations)
        self.head = nn.Linear(3 * ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x (B, T, F) -> (B,)
        h = self.inp(x.transpose(1, 2))
        for block in self.blocks:
            h = h + block(h)  # 잔차 연결: 층을 쌓아도 학습이 안정적이다
        last = h[:, :, -3:].mean(dim=2)  # 마지막 1초(3프레임)의 상태
        return self.head(torch.cat([last, h.mean(dim=2), h.amax(dim=2)], dim=1)).squeeze(1)


class GRUNet(nn.Module):
    def __init__(self, n_in: int = N_FEATURES, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(self.inp(x))
        return self.head(h[-1]).squeeze(1)


ARCHS = {"cnn": ConvNet, "gru": GRUNet}


def padded(x: np.ndarray, window: int = WINDOW) -> torch.Tensor:
    """트랙별 시간축 특징 (트랙 수, 프레임, F) 앞에 window-1개의 0 프레임을 붙인 텐서. 창을 자를 때 쓴다."""
    pad = np.zeros((x.shape[0], window - 1, x.shape[2]), dtype=np.float32)
    return torch.from_numpy(np.concatenate([pad, x.astype(np.float32)], axis=1))


def gather_windows(xp: torch.Tensor, track_idx: torch.Tensor, t: torch.Tensor, window: int = WINDOW) -> torch.Tensor:
    """padded 텐서에서 (트랙, 프레임 t)마다 t에서 끝나는 창 (B, window, F)을 모은다 (smoke_seq.windows와 같다)."""
    steps = t[:, None] + torch.arange(window)[None, :]
    return xp[track_idx[:, None], steps]


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """평균 정밀도(AP): 점수 순으로 정렬했을 때 양성이 나올 때마다의 정밀도 평균. 학습 중 조기 종료 기준."""
    order = np.argsort(-scores, kind="stable")
    hits = labels[order] == 1
    if not hits.any():
        return float("nan")
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


@torch.no_grad()
def predict(model: nn.Module, xp: torch.Tensor, track_idx: np.ndarray, t: np.ndarray, batch: int = 2048) -> np.ndarray:
    """(트랙, 프레임) 목록의 흡연 확률(0~1)."""
    model.eval()
    out = []
    for i in range(0, len(t), batch):
        ti = torch.from_numpy(track_idx[i:i + batch]).long()
        tt = torch.from_numpy(t[i:i + batch]).long()
        out.append(torch.sigmoid(model(gather_windows(xp, ti, tt))).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
