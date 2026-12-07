"""Triton에 올린 보조기구 탐지기 엔진(FP16, INT8)의 aids_v2 val(dev) mAP를 잰다(7.6 정확도 확인, INT8 기록).

Ultralytics 검증과 같은 방식으로 센다: 점수 0.001 이상, IoU 0.50~0.95(0.05 간격) 10단계, 같은 짝짓기
(BaseValidator.match_predictions의 기본 방식), 같은 AP 계산(ap_per_class). 정답은 YOLO 형식 라벨 파일이다.

--backend torch: 같은 탐지기를 PyTorch(Ultralytics predict, FP16)로 돌려 같은 방식으로 잰다(엔진 비교의 기준).
  Ultralytics 학습 중 검증은 묶음 모양에 여유 패딩(0.5 stride)을 더해 1920x1080 영상을 576x992로 넣지만,
  predict와 서빙은 544x960(32의 배수로 최소 패딩)을 쓴다. 입력이 달라 학습 때 검증값과 바로 비교하지 않고,
  같은 입력 크기의 PyTorch 값과 비교한다.

실행: uv run python scripts/eval_aid_triton.py --model aid
      uv run python scripts/eval_aid_triton.py --backend torch
출력: WORK_DIR/serving/aid_map_<model 또는 torch>.json (클래스별 AP50, AP50-95)
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics.utils.metrics import ap_per_class

from msevents.config import load_paths
from msevents.mobility import AID_CLASSES
from msevents.triton import AID_HW, TritonModels, decode_detections, letterbox

IOUV = np.linspace(0.5, 0.95, 10)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred_cls: np.ndarray, true_cls: np.ndarray, iou: np.ndarray) -> np.ndarray:
    """Ultralytics BaseValidator.match_predictions(기본 방식)와 같은 짝짓기. iou: (정답 수, 예측 수)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    iou = iou * (true_cls[:, None] == pred_cls)
    for i, thr in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def read_labels(path, shape) -> tuple[np.ndarray, np.ndarray]:
    """YOLO 라벨(클래스, 중심 x, 중심 y, 너비, 높이; 0~1) -> 클래스 (N,), 박스 xyxy 픽셀 (N, 4)."""
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros(0, dtype=int), np.zeros((0, 4))
    a = np.loadtxt(path, ndmin=2)
    h, w = shape
    xy, wh = a[:, 1:3] * [w, h], a[:, 3:5] * [w, h]
    return a[:, 0].astype(int), np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)


def triton_detections(models: TritonModels, frames: list[np.ndarray]) -> list[dict]:
    """Triton 엔진으로 프레임 묶음을 추론해 원본 좌표 탐지(점수 0.001 이상)로 돌려준다."""
    lbs = [letterbox(f, AID_HW) for f in frames]
    raw = models.aid(np.stack([lb.image for lb in lbs]))
    return [decode_detections(raw[k], lb, f.shape[:2], conf=0.001) for k, (f, lb) in enumerate(zip(frames, lbs))]


def torch_detections(weights):
    """PyTorch(Ultralytics predict, FP16, 긴 변 960)로 추론하는 함수를 만든다. 반환 형식은 triton_detections와 같다."""
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def infer(frames: list[np.ndarray]) -> list[dict]:
        out = []
        for f in frames:  # 한 장씩: 모양이 다른 프레임이 섞이면 묶음 전체를 정사각형으로 채우므로 서빙과 달라진다
            b = model.predict(f, imgsz=AID_HW[1], conf=0.001, half=True, max_det=300, verbose=False)[0].boxes
            out.append({"box": b.xyxy.cpu().numpy(), "score": b.conf.cpu().numpy(), "cls": b.cls.cpu().numpy()})
        return out

    return infer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="aid", help="Triton 모델 이름 (aid, aid_int8)")
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--backend", choices=["triton", "torch"], default="triton")
    args = parser.parse_args()

    paths = load_paths()
    root = paths.work_dir / "datasets" / "aids_v2"
    images = [root / p.strip().removeprefix("./") for p in (root / "val.txt").read_text().splitlines() if p.strip()]
    if args.backend == "triton":
        models = TritonModels(args.url, aid_model=args.model)
        infer = lambda frames: triton_detections(models, frames)
    else:
        infer = torch_detections(paths.runs / "aid" / "aid_p2strip_s960" / "weights" / "best.pt")
    stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
    for i in tqdm(range(0, len(images), args.batch), desc=f"val {args.model}", mininterval=10):
        frames = [cv2.imread(str(p)) for p in images[i:i + args.batch]]
        for k, (f, det) in enumerate(zip(frames, infer(frames))):
            label = root / "labels" / "val" / (images[i + k].stem + ".txt")
            tcls, tbox = read_labels(label, f.shape[:2])
            pcls = det["cls"].astype(int)
            correct = (match(pcls, tcls, iou_matrix(tbox, det["box"])) if len(tcls) and len(pcls)
                       else np.zeros((len(pcls), len(IOUV)), dtype=bool))
            stats["tp"].append(correct)
            stats["conf"].append(det["score"])
            stats["pred_cls"].append(pcls)
            stats["target_cls"].append(tcls)
    s = {k: np.concatenate(v) for k, v in stats.items()}
    res = ap_per_class(s["tp"], s["conf"], s["pred_cls"], s["target_cls"])
    ap, classes = res[5], res[6]
    per_class = {AID_CLASSES[c]: {"AP50": float(ap[j, 0]), "AP50-95": float(ap[j].mean())}
                 for j, c in enumerate(classes)}
    name = args.model if args.backend == "triton" else "torch"
    out = {"model": name, "images": len(images), "per_class": per_class,
           "map50_95_wheelchair_crutches": float(np.mean([per_class[c]["AP50-95"] for c in ("wheelchair", "crutches")
                                                          if c in per_class]))}
    path = paths.work_dir / "serving" / f"aid_map_{name}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
