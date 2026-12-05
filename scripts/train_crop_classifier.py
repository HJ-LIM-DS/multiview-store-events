"""흡연 검증용 소형 분류기(H5의 VLM 비교 대상)를 train 크롭으로 학습하고, dev/test 후보 크롭에 점수를 낸다. GPU를 쓴다.

- 입력: scripts/verify_candidates.py --split train 이 고르고 scripts/extract_crops.py 가 저장한 얼굴·손 크롭과 정답(1/0).
- 모델: ImageNet 사전학습 ResNet-18(가중치 1,100만 개)의 마지막 층을 출력 1개로 바꿔 전체를 미세조정한다.
  크롭을 224x224로 늘이거나 줄여 넣는다(크롭은 대부분 정사각형이라 비율이 거의 안 바뀐다).
- 학습: AdamW(lr 3e-4), 배치 64, 양성 가중 BCE, 최대 15에폭. 좌우 뒤집기와 약한 밝기·대비 변화로 늘린다.
  train 세션의 10%(이름순 10번째마다, H6과 같은 세션)를 떼어 평균 정밀도로 조기 종료한다(인내 3에폭).
  dev는 학습 중에 보지 않는다. 기준값은 scripts/tune_verifier.py가 dev 후보로 정한다.
- 점수: 로짓(높을수록 흡연). 후보 한 줄마다 그 후보 크롭의 점수.

실행
  학습+dev 점수: uv run python scripts/train_crop_classifier.py --score dev_final
  test 점수    : uv run python scripts/train_crop_classifier.py --score-only --score test_final --allow-test
출력: WORK_DIR/runs/verify/classifier_s<seed>/ (model.pt, history.json),
      WORK_DIR/verify/<score 이름>/scores_classifier.csv (clip_id, track, frame, crop_id, score)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_smoke_model import holdout_sessions

from msevents.config import load_paths
from msevents.embedders import MEAN, STD
from msevents.smoke_model import average_precision

SIZE = 224


def load_crop(path: Path) -> np.ndarray:
    """PNG 크롭 -> RGB uint8 (SIZE, SIZE, 3). 메모리를 아끼려고 정수로 들고 있다가 배치마다 실수로 바꾼다."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(image[:, :, ::-1])


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(B, H, W, 3) 0~1 실수 -> ImageNet 정규화한 (B, 3, H, W)."""
    return torch.from_numpy(((images - MEAN) / STD).transpose(0, 3, 1, 2).copy())


def as_float(images: np.ndarray) -> np.ndarray:
    return images.astype(np.float32) / 255.0


def augment(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """좌우 뒤집기(반반)와 약한 밝기(x0.8~1.2)·대비 변화. 담배·손 모양은 바꾸지 않는 변화만 쓴다."""
    out = images.copy()
    flip = rng.random(len(out)) < 0.5
    out[flip] = out[flip, :, ::-1]
    gain = rng.uniform(0.8, 1.2, size=(len(out), 1, 1, 1)).astype(np.float32)
    mean = out.mean(axis=(1, 2, 3), keepdims=True)
    contrast = rng.uniform(0.8, 1.2, size=(len(out), 1, 1, 1)).astype(np.float32)
    return np.clip((out - mean) * contrast + mean * gain, 0.0, 1.0)


def build_model() -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)  # 처음 한 번 torch hub 캐시로 내려받는다
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, device: str, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = to_tensor(as_float(images[i:i + batch])).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            out.append(model(x).float().squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def load_set(root: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """후보 표(crop_id 기준 중복 제거)와 크롭 이미지 배열."""
    table = pd.read_csv(root / "candidates.csv")
    crops = table.drop_duplicates("crop_id").reset_index(drop=True)
    images = np.stack([load_crop(root / "crops" / f"{c}.png") for c in crops["crop_id"]]) if len(crops) else \
        np.zeros((0, SIZE, SIZE, 3), dtype=np.uint8)
    return crops, images


def train(args, paths, out_dir: Path, device: str) -> nn.Module:
    crops, images = load_set(paths.work_dir / "verify" / "train")
    y = crops["label"].to_numpy().astype(np.float32)
    held = crops["session"].isin(holdout_sessions(crops["session"].to_numpy())).to_numpy()
    tr, ho = np.flatnonzero(~held), np.flatnonzero(held)
    pos_weight = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
    print(f"학습 크롭 {len(tr)} (양성 {int(y[tr].sum())}), 조기 종료용 {len(ho)} (양성 {int(y[ho].sum())}), "
          f"양성 가중치 {pos_weight:.2f}")

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    run = None
    if not args.no_wandb:
        from msevents.experiment import init_run

        run = init_run("verify_classifier", config={**vars(args), "pos_weight": pos_weight, "n_train": len(tr),
                                                    "n_holdout": len(ho)},
                       name=f"h5_classifier_s{args.seed}", group="H5", tags=["H5"])
    history, best_ap, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        order = rng.permutation(tr)
        total = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            x = to_tensor(augment(as_float(images[b]), rng)).to(device)
            target = torch.from_numpy(y[b]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                loss = loss_fn(model(x).float().squeeze(1), target)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss) * len(b)
        ap = average_precision(predict(model, images[ho], device), y[ho])
        row = {"epoch": epoch, "train_loss": total / len(order), "holdout_ap": ap, "seconds": time.time() - start}
        history.append(row)
        print(json.dumps(row), flush=True)
        if run is not None:
            run.log(row)
        if best_state is None or ap > best_ap:  # 첫 에폭은 AP가 NaN(조기 종료용에 양성이 없음)이어도 남긴다
            best_ap, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda r: r["holdout_ap"])["epoch"]
    torch.save({"state_dict": best_state, "args": vars(args)}, out_dir / "model.pt")
    summary = {"seed": args.seed, "best_epoch": best_epoch, "holdout_ap": best_ap, "pos_weight": pos_weight,
               "history": history}
    (out_dir / "history.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if run is not None:
        run.summary.update({"best_epoch": best_epoch, "best_holdout_ap": best_ap})
        run.finish()
    print(f"학습 완료: 최고 {best_epoch}에폭, 조기 종료용 AP {best_ap:.3f}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", nargs="+", default=[], help="점수를 낼 WORK_DIR/verify/ 아래 후보 폴더 이름들")
    parser.add_argument("--score-only", action="store_true", help="학습하지 않고 저장한 모델로 점수만 낸다")
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    if any(n.startswith("test") for n in args.score) and not args.allow_test:
        raise SystemExit("test 후보는 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = paths.work_dir / "runs" / "verify" / f"classifier_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.score_only:
        model = build_model().to(device)
        model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device)["state_dict"])
    else:
        model = train(args, paths, out_dir, device)

    for name in args.score:
        root = paths.work_dir / "verify" / name
        crops, images = load_set(root)
        start = time.perf_counter()
        crops["score"] = predict(model, images, device)
        seconds = time.perf_counter() - start
        table = pd.read_csv(root / "candidates.csv").merge(crops[["crop_id", "score"]], on="crop_id")
        table[["clip_id", "track", "frame", "crop_id", "score"]].to_csv(root / "scores_classifier.csv", index=False,
                                                                       lineterminator="\n")
        info = {"verifier": "classifier", "n_candidates": len(table), "n_crops": len(crops),
                "seconds": seconds, "crops_per_s": len(crops) / seconds if seconds else None}
        (root / "scores_classifier_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"{name}: 후보 {len(table)}개, 크롭 {len(crops)}개 점수 저장")


if __name__ == "__main__":
    main()
