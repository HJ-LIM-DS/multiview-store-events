"""보조기구 탐지기 INT8 보정용 입력 묶음과 보정용 ONNX를 만든다(7.6). train 이미지만 쓴다(dev는 정확도 비교에 쓰므로 뺀다).

1) aids_v2 train 이미지 목록에서 고르게 N장을 골라 서빙과 같은 레터박스(544x960, RGB uint8 NCHW)로 저장한다.
   TensorRT 컨테이너에는 OpenCV가 없어서, 보정 입력은 여기서 미리 만들고 컨테이너의 보정 스크립트
   (serving/calib_loader.py)는 이 파일만 읽는다.
2) 서빙용 aid.onnx는 입력이 uint8인데, TensorRT 보정기는 float32 입력만 받는다. 그래서 입력 형식만 float32로 바꾼
   보정용 ONNX를 따로 만든다. 첫 노드가 float 변환(Cast)이라 float32를 넣으면 그대로 지나가고, 그래프 안 텐서 이름이
   모두 같으므로 이 그래프로 만든 보정 캐시(텐서별 크기 범위)를 uint8 입력 엔진을 만들 때 그대로 쓸 수 있다.

실행: uv run python scripts/make_int8_calib.py
출력: WORK_DIR/serving/calib/aid_calib.npy (N, 3, 544, 960) uint8, WORK_DIR/serving/calib/aid_calib_f32.onnx
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import onnx
from onnx import TensorProto

from msevents.config import load_paths
from msevents.triton import AID_HW, letterbox


def float_input_copy(src, dst) -> None:
    """uint8 입력 ONNX의 입력 형식만 float32로 바꿔 저장한다(값은 그대로 0~255를 넣는다)."""
    model = onnx.load(str(src))
    first = model.graph.node[0]
    assert first.op_type == "Cast" and first.input[0] == model.graph.input[0].name, "첫 노드가 입력 변환이 아니다"
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=256)
    args = parser.parse_args()
    paths = load_paths()
    out_dir = paths.work_dir / "serving" / "calib"
    out_dir.mkdir(parents=True, exist_ok=True)

    root = paths.work_dir / "datasets" / "aids_v2"
    names = [p.strip().removeprefix("./") for p in (root / "train.txt").read_text().splitlines() if p.strip()]
    picked = [names[i] for i in np.linspace(0, len(names) - 1, args.n).astype(int)]
    out = np.stack([letterbox(cv2.imread(str(root / p)), AID_HW).image for p in picked])
    np.save(out_dir / "aid_calib.npy", out)
    print(f"{out.shape} -> {out_dir / 'aid_calib.npy'}")

    float_input_copy(paths.work_dir / "serving" / "onnx" / "aid.onnx", out_dir / "aid_calib_f32.onnx")
    print(f"보정용 ONNX -> {out_dir / 'aid_calib_f32.onnx'}")


if __name__ == "__main__":
    main()
