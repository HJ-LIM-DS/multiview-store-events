"""Polygraphy INT8 보정 입력 공급 스크립트(TensorRT 컨테이너 안에서 쓴다). numpy만 쓴다.

scripts/make_int8_calib.py가 만든 train 이미지 묶음을 8장씩 내보낸다.
TensorRT 보정기는 float32 입력만 받으므로 0~255 값을 float32로 바꿔 보낸다(보정용 ONNX의 입력도 float32다).
"""

import numpy as np

CALIB = "/work/serving/calib/aid_calib.npy"
BATCH = 8


def load_data():
    data = np.load(CALIB, mmap_mode="r")
    for i in range(0, len(data) - BATCH + 1, BATCH):
        yield {"images": np.ascontiguousarray(data[i:i + BATCH], dtype=np.float32)}
