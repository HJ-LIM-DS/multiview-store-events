"""서빙(Triton)에 올릴 세 모델을 ONNX로 내보낸다. TensorRT 엔진은 이 ONNX로 TensorRT 컨테이너 안에서 만든다.

- pose : yolo26m-pose (포즈 캐시와 같은 모델), 입력 1x3x384x640
- aid  : 최종 보조기구 탐지기 aid_p2strip_s960 best.pt, 입력 1x3x544x960
- osnet: OSNet-AIN x1.0 (H2에서 고른 임베딩), 입력 1x3x256x128, 출력은 길이 1로 정규화한 512차원 벡터

입력 크기는 1920x1080 프레임을 긴 변 기준으로 줄인 뒤(640 -> 640x360, 960 -> 960x540) 32의 배수로 위아래를
채운 크기다. 캐시를 만들 때 Ultralytics가 같은 크기의 프레임 묶음에 쓴 레터박스 크기와 같다.
배치 축만 동적이다(엔진은 최대 배치까지 받도록 만든다).

YOLO26은 NMS가 없는 구조라 출력이 (배치, 300, 6) [x1, y1, x2, y2, 점수, 클래스] 이고, 포즈는 뒤에 관절 17x3이 붙은
(배치, 300, 57) 이다. 점수 기준 거르기와 원본 좌표로 되돌리기는 클라이언트(msevents.triton)가 한다.

입력은 RGB uint8(0~255)로 바꾼다. 0~1 나누기와 평균·표준편차 정규화를 그래프 맨 앞에 넣어, 클라이언트가 float32 대신
uint8을 보내게 한다. 서버(Docker 안)와 클라이언트(WSL)는 메모리를 공유하지 못해 프레임을 네트워크로 보내므로
전송량이 4분의 1로 준다.

실행: uv run python scripts/export_onnx.py
출력: WORK_DIR/serving/onnx/{pose,aid,osnet}.onnx + export_info.json
"""

from __future__ import annotations

import json
import os
import shutil

# Ultralytics가 모자란 패키지를 몰래 설치하지 않게 한다(의존성은 pyproject의 serve 추가 의존성으로 관리)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import numpy as np
import onnx
import torch
import ultralytics
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO

from msevents.config import load_paths
from msevents.embedders import MEAN, OSNET_WEIGHTS, STD, load_osnet

POSE_HW = (384, 640)
AID_HW = (544, 960)
OSNET_HW = (256, 128)
OPSET = 17


def export_yolo(weights, hw: tuple[int, int], out_path) -> dict:
    """Ultralytics로 ONNX를 만들고(가중치 옆에 생김) 서빙 폴더로 옮긴다."""
    model = YOLO(str(weights))
    made = model.export(format="onnx", imgsz=list(hw), dynamic=True, simplify=True, opset=OPSET, half=False,
                        device="cpu")
    shutil.move(made, out_path)
    return {"weights": str(weights), "input_hw": list(hw)}


class NormalizedOSNet(torch.nn.Module):
    """OSNet 출력에 길이 1 정규화까지 넣어, 서버가 바로 코사인 유사도용 벡터를 돌려주게 한다."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.nn.functional.normalize(self.model(x), dim=1)


def export_osnet(weights, out_path) -> dict:
    model = NormalizedOSNet(load_osnet(weights)).eval()
    x = torch.randn(2, 3, *OSNET_HW)
    torch.onnx.export(model, x, str(out_path), opset_version=OPSET, input_names=["images"], output_names=["embeddings"],
                      dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}}, dynamo=False)
    return {"weights": str(weights), "input_hw": list(OSNET_HW)}


def with_uint8_input(path, mean: list[float] | None = None, std: list[float] | None = None) -> None:
    """ONNX의 첫 입력을 uint8로 바꾸고, 그 뒤에 float 변환과 정규화를 넣는다(파일을 덮어쓴다).

    mean·std가 없으면 x / 255 (YOLO), 있으면 (x / 255 - mean) / std 를 채널별로 한다(OSNet, ImageNet 값).
    (x / 255 - mean) / std = x * (1 / (255 std)) + (-mean / std) 이므로 곱하기 하나, 더하기 하나로 만든다.
    """
    model = onnx.load(str(path))
    graph = model.graph
    name = graph.input[0].name
    inner = name + "_normalized"
    for node in graph.node:  # 원래 입력을 읽던 노드들이 정규화한 값을 읽게 바꾼다
        for i, x in enumerate(node.input):
            if x == name:
                node.input[i] = inner
    mean = np.zeros(3, np.float32) if mean is None else np.asarray(mean, np.float32)
    std = np.ones(3, np.float32) if std is None else np.asarray(std, np.float32)
    scale = (1.0 / (255.0 * std)).reshape(1, 3, 1, 1).astype(np.float32)
    shift = (-mean / std).reshape(1, 3, 1, 1).astype(np.float32)
    graph.initializer.extend([numpy_helper.from_array(scale, name + "_scale"),
                              numpy_helper.from_array(shift, name + "_shift")])
    nodes = [helper.make_node("Cast", [name], [name + "_float"], to=TensorProto.FLOAT),
             helper.make_node("Mul", [name + "_float", name + "_scale"], [name + "_scaled"]),
             helper.make_node("Add", [name + "_scaled", name + "_shift"], [inner])]
    for node in reversed(nodes):  # 그래프 맨 앞(위상 순서상 먼저)에 넣는다
        graph.node.insert(0, node)
    graph.input[0].type.tensor_type.elem_type = TensorProto.UINT8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def decompose_instance_norm(path) -> int:
    """InstanceNormalization 노드를 기본 연산으로 풀어 쓴다(파일을 덮어쓴다). 바꾼 노드 수를 돌려준다.

    TensorRT 10.16은 이 노드를 전용 커널 하나로 바꾸는데, 그 커널이 엔진의 최적 배치 크기에서만 돌고 다른 배치
    크기에서는 실행 오류(CUDA 720)가 난다. 같은 계산을 평균·분산·나누기로 풀어 쓰면 전용 커널을 쓰지 않는다.
      y = (x - mean) / sqrt(var + eps) * scale + bias   (mean, var는 채널마다 공간 축 H, W로 구한다)
    """
    model = onnx.load(str(path))
    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    new_nodes, count = [], 0
    for node in graph.node:
        if node.op_type != "InstanceNormalization":
            new_nodes.append(node)
            continue
        count += 1
        x, scale, bias = node.input
        y = node.output[0]
        eps = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
        p = f"{node.name or y}_dec"
        # 채널별 scale·bias (C,)를 (1, C, 1, 1)로 바꿔 둔 상수를 새로 만든다
        for src, dst in ((scale, p + "_scale"), (bias, p + "_bias")):
            arr = numpy_helper.to_array(inits[src]).astype(np.float32).reshape(1, -1, 1, 1)
            graph.initializer.append(numpy_helper.from_array(arr, dst))
        graph.initializer.append(numpy_helper.from_array(np.array(eps, np.float32), p + "_eps"))
        new_nodes += [
            helper.make_node("ReduceMean", [x], [p + "_mean"], axes=[2, 3], keepdims=1),
            helper.make_node("Sub", [x, p + "_mean"], [p + "_diff"]),
            helper.make_node("Mul", [p + "_diff", p + "_diff"], [p + "_sq"]),
            helper.make_node("ReduceMean", [p + "_sq"], [p + "_var"], axes=[2, 3], keepdims=1),
            helper.make_node("Add", [p + "_var", p + "_eps"], [p + "_vareps"]),
            helper.make_node("Sqrt", [p + "_vareps"], [p + "_std"]),
            helper.make_node("Div", [p + "_diff", p + "_std"], [p + "_norm"]),
            helper.make_node("Mul", [p + "_norm", p + "_scale"], [p + "_scaled"]),
            helper.make_node("Add", [p + "_scaled", p + "_bias"], [y]),
        ]
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return count


def describe(path) -> dict:
    """ONNX 그래프의 입력·출력 이름과 모양을 기록한다(Triton 설정 파일과 맞는지 확인용)."""
    graph = onnx.load(str(path)).graph

    def shape(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]

    return {"inputs": {v.name: shape(v) for v in graph.input}, "outputs": {v.name: shape(v) for v in graph.output}}


def main() -> None:
    paths = load_paths()
    out_dir = paths.work_dir / "serving" / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "onnx": onnx.__version__, "opset": OPSET}
    info["pose"] = export_yolo(paths.weights / "yolo26m-pose.pt", POSE_HW, out_dir / "pose.onnx")
    info["aid"] = export_yolo(paths.runs / "aid" / "aid_p2strip_s960" / "weights" / "best.pt", AID_HW,
                              out_dir / "aid.onnx")
    info["osnet"] = export_osnet(paths.weights / OSNET_WEIGHTS, out_dir / "osnet.onnx")
    with_uint8_input(out_dir / "pose.onnx")
    with_uint8_input(out_dir / "aid.onnx")
    with_uint8_input(out_dir / "osnet.onnx", MEAN.tolist(), STD.tolist())
    info["osnet"]["instance_norm_decomposed"] = decompose_instance_norm(out_dir / "osnet.onnx")
    info["input"] = "RGB uint8 NCHW (정규화는 그래프 안에서)"
    for name in ("pose", "aid", "osnet"):
        info[name].update(describe(out_dir / f"{name}.onnx"))
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
