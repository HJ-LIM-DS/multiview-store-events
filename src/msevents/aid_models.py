"""보조기구 탐지기 구조 비교(H1)에 쓰는 직접 만든 층과, 사전학습 가중치를 구조가 다른 모델로 옮기는 도구.

1) StripPool (strip pooling 문맥 블록, Hou et al. CVPR 2020 "Strip Pooling"의 단순화판)
   - 지팡이처럼 가늘고 긴 물체는 정사각형 창(3x3 합성곱, 정사각형 풀링)으로는 한쪽 방향의 긴 문맥을 담기 어렵다.
   - 특징 지도를 가로 한 줄(1 x W)과 세로 한 줄(H x 1)로 평균 내고, 각 방향으로 1차원 합성곱을 한 뒤 다시 펼쳐 더한다.
     그러면 위치 (y, x)는 "y행 전체"와 "x열 전체"의 정보를 함께 받는다. 이를 0~1 사이 주의(attention) 지도로 바꿔
     원래 특징에 곱한다.
   - 출력 = x + gamma * (x * 주의 지도). gamma는 0에서 시작하는 학습 가능한 값이다.
     처음에는 블록이 아무 일도 하지 않으므로(항등 함수), 사전학습된 탐지 머리가 받는 입력이 학습 시작 때 그대로다.
   - 평균은 AdaptiveAvgPool 대신 mean()으로 구한다. AdaptiveAvgPool의 CUDA 역전파는 결정적(deterministic)이지 않아
     같은 시드로 돌려도 결과가 조금씩 달라지기 때문이다.

2) 가중치 옮기기 (transfer)
   - Ultralytics 기본 동작은 "이름과 모양이 같은 텐서"만 옮긴다. 층을 끼워 넣으면 뒤쪽 층 번호가 밀려서
     역할이 같은 층도 이름이 달라져 옮겨지지 않는다(예: Detect가 23번에서 26번이 됨).
   - 그래서 조건마다 "새 층 번호 -> 원래 층 번호" 대응표를 설정 파일에 적고, 그 표대로 옮긴다.
   - P2 층을 더하면 Detect의 갈래(cv2.0, cv2.1, ...)가 3개에서 4개가 된다. 새 갈래 0번은 P2라 대응이 없고,
     1~3번은 원래 0~2번(P3~P5)과 대응한다. 이것도 표로 적는다.
   - 대응표에 없는 층(새로 생긴 층)은 무작위 초기값 그대로 둔다. 몇 개를 옮겼는지는 학습 폴더에 기록한다.
"""

from __future__ import annotations

# Detect 머리 안에서 출력 갈래(P3, P4, ...)별로 번호가 붙는 하위 모듈 이름
DETECT_BRANCH_LISTS = ("cv2", "cv3", "one2one_cv2", "one2one_cv3")


def expand_layer_map(ranges: list[list[int]]) -> dict[int, int]:
    """[[새 시작, 새 끝, 원래 시작], ...] 형식의 구간 목록을 {새 층 번호: 원래 층 번호} 표로 펼친다."""
    out: dict[int, int] = {}
    for new_start, new_end, old_start in ranges:
        for k in range(new_end - new_start + 1):
            out[new_start + k] = old_start + k
    return out


def remap_key(key: str, layer_map: dict[int, int], detect_layer: int | None = None,
              branch_map: dict[int, int] | None = None) -> str | None:
    """새 모델의 가중치 이름을 대응하는 사전학습 가중치 이름으로 바꾼다. 대응이 없으면 None.

    예) "model.26.cv2.0.0.conv.weight" -> "model.23.cv2.0.0.conv.weight" (Detect 층 번호만 바뀐 경우)
        "model.33.cv3.1.0.0.conv.weight" -> "model.23.cv3.0.0.0.conv.weight" (P2 추가로 갈래 번호도 바뀐 경우)
    """
    parts = key.split(".")
    if len(parts) < 3 or parts[0] != "model" or not parts[1].isdigit():
        return None
    new_layer = int(parts[1])
    if new_layer not in layer_map:
        return None
    parts[1] = str(layer_map[new_layer])
    if new_layer == detect_layer and branch_map is not None and parts[2] in DETECT_BRANCH_LISTS:
        branch = int(parts[3])
        if branch not in branch_map:
            return None
        parts[3] = str(branch_map[branch])
    return ".".join(parts)


def transfer_state(new_state: dict, old_state: dict, layer_map: dict[int, int], detect_layer: int | None = None,
                   branch_map: dict[int, int] | None = None) -> tuple[dict, dict]:
    """대응표에 따라 old_state의 텐서를 new_state 자리로 옮긴 새 state_dict와 개수 기록을 돌려준다.

    모양(shape)이 다르면 옮기지 않는다(예: 입력 채널이 달라진 층, 클래스 수가 다른 분류 층).
    """
    merged = dict(new_state)
    stats = {"total": len(new_state), "transferred": 0, "no_source": 0, "shape_mismatch": 0}
    for key, value in new_state.items():
        old_key = remap_key(key, layer_map, detect_layer, branch_map)
        if old_key is None or old_key not in old_state:
            stats["no_source"] += 1
            continue
        if tuple(old_state[old_key].shape) != tuple(value.shape):
            stats["shape_mismatch"] += 1
            continue
        merged[key] = old_state[old_key]
        stats["transferred"] += 1
    return merged, stats


# torch는 ml 추가 의존성이다. CI(torch 없음)에서도 위의 순수 함수는 가져다 검사할 수 있게 한다.
# StripPool은 반드시 모듈 최상위에 정의한다. 학습 체크포인트(last.pt, best.pt)는 모델을 pickle로 저장하는데,
# 함수 안에서 만든 클래스는 pickle로 저장·복원할 수 없기 때문이다.
try:
    import torch
    from torch import nn
except ImportError:
    torch = nn = None

if nn is not None:

    class StripPool(nn.Module):
        """가로·세로 띠 모양 문맥으로 만든 주의 지도를 곱하는 블록. 입력과 출력의 채널 수가 같다."""

        def __init__(self, c: int, reduction: int = 4):
            super().__init__()
            mid = max(c // reduction, 16)
            self.c = c
            self.reduce = nn.Sequential(nn.Conv2d(c, mid, 1, bias=False), nn.BatchNorm2d(mid))
            self.conv_h = nn.Sequential(nn.Conv2d(mid, mid, (3, 1), padding=(1, 0), bias=False), nn.BatchNorm2d(mid))
            self.conv_w = nn.Sequential(nn.Conv2d(mid, mid, (1, 3), padding=(0, 1), bias=False), nn.BatchNorm2d(mid))
            self.fuse = nn.Conv2d(mid, c, 1)
            self.gamma = nn.Parameter(torch.zeros(1))  # 0에서 시작: 학습 초기에는 항등 함수

        def forward(self, x):
            assert x.shape[1] == self.c, f"StripPool 채널 수가 맞지 않음: 설정 {self.c}, 입력 {x.shape[1]}"
            y = self.reduce(x)
            h = self.conv_h(y.mean(dim=3, keepdim=True))  # 행마다 가로 전체 평균 (B, mid, H, 1)
            w = self.conv_w(y.mean(dim=2, keepdim=True))  # 열마다 세로 전체 평균 (B, mid, 1, W)
            attn = torch.sigmoid(self.fuse(torch.relu(h + w)))  # 더하면 (B, mid, H, W)로 펼쳐진다
            return x + self.gamma * x * attn

else:
    StripPool = None


def register_ultralytics_modules() -> None:
    """Ultralytics의 구조 해석기(parse_model)가 yaml에 적힌 'StripPool'을 찾을 수 있게 등록한다.

    parse_model은 yaml의 모듈 이름을 ultralytics.nn.tasks 모듈의 전역 이름에서 찾는다. 등록되지 않은 모듈은
    입력과 출력 채널이 같다고 보고 yaml의 인자를 그대로 넘기므로, yaml에 채널 수를 직접 적는다(s 크기 기준).
    """
    from ultralytics.nn import tasks

    tasks.StripPool = StripPool
