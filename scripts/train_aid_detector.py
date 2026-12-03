"""보조기구(휠체어·목발·지팡이) 탐지기를 학습하고, dev(val)에서 클래스별 성능을 기록한다.

실행: uv run python scripts/train_aid_detector.py --config configs/aid/baseline.yaml
출력: WORK_DIR/runs/aid/<name>/ (가중치, 학습 곡선, val_per_class.csv) + W&B 실행 기록

주의: dev에는 지팡이 세션이 없다(지팡이 학습 세션이 3개뿐이라 모두 학습에 썼다).
      그래서 여기서 나오는 지팡이 성능은 없고, 지팡이는 test 평가(베이스라인·최종 각 1회)에서만 본다.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

from msevents.config import REPO_ROOT, load_paths
from msevents.yolo_wandb import RUN_ID_FILE, WandbLogger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="예: configs/aid/baseline.yaml")
    parser.add_argument("--smoke", action="store_true", help="코드 점검용: 1에폭, 학습 데이터 2%%, W&B 오프라인")
    parser.add_argument("--resume", action="store_true",
                        help="멈춘 학습을 같은 폴더의 last.pt에서 이어서 한다 (W&B도 같은 실행에 이어서 기록)")
    args = parser.parse_args()

    config_path = (REPO_ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.smoke:  # 긴 학습을 띄우기 전에 데이터 읽기, 콜백, 평가, 기록까지 한 바퀴 돌려 본다
        os.environ["WANDB_MODE"] = "offline"
        cfg["name"] += "_smoke"
        cfg["train"].update(epochs=1, fraction=0.02)
    paths = load_paths()
    dataset_dir = paths.datasets / cfg["dataset"]
    data_yaml = dataset_dir / "data.yaml"
    # 구조 정의: 저장소 안에 그 경로의 파일이 있으면 직접 만든 yaml, 없으면 Ultralytics 내장 이름으로 본다
    model_def = cfg["model"]
    if (REPO_ROOT / model_def).is_file():
        model_def = str((REPO_ROOT / model_def).resolve())

    # Ultralytics는 AMP 점검용 가중치(yolo26n.pt) 등을 '현재 폴더' 기준으로 찾고 내려받는다.
    # 저장소에 파일이 생기지 않도록 작업 폴더로 이동해서 실행한다. (위 경로들은 이미 절대 경로로 정해 둠)
    paths.weights.mkdir(parents=True, exist_ok=True)
    os.chdir(paths.work_dir)

    dataset_info = json.loads((dataset_dir / "info.json").read_text(encoding="utf-8"))
    extra_config = {"config_file": args.config, "dataset": cfg["dataset"], "dataset_info": dataset_info}
    if args.resume:
        # 학습은 에폭이 끝날 때마다 last.pt에 가중치·옵티마이저 상태·에폭 번호를 저장한다.
        # Ultralytics의 resume은 그 파일에 들어 있는 학습 인자(출력 폴더 포함)를 그대로 되살려 이어서 돈다.
        run_dir = paths.runs / "aid" / cfg["name"]
        id_file = run_dir / RUN_ID_FILE
        run_id = id_file.read_text(encoding="utf-8").strip() if id_file.is_file() else None
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        logger = WandbLogger("aid_train", name=cfg["name"], extra_config=extra_config, run_id=run_id)
        logger.attach(model)
        model.train(resume=True)
    else:
        model = YOLO(model_def)
        model.load(str(paths.weights / cfg["weights"]))  # 이름이 같고 모양이 같은 층만 사전학습 가중치를 옮긴다
        logger = WandbLogger("aid_train", name=cfg["name"], extra_config=extra_config)
        logger.attach(model)
        model.train(data=str(data_yaml), project=str(paths.runs / "aid"), name=cfg["name"], **cfg["train"])

    # 학습이 끝나면 가장 좋았던 가중치(best.pt)로 dev를 다시 평가해 클래스별 지표를 남긴다.
    save_dir = Path(model.trainer.save_dir)
    best = YOLO(str(save_dir / "weights" / "best.pt"))
    metrics = best.val(data=str(data_yaml), split="val", imgsz=cfg["train"]["imgsz"], batch=16,
                       project=str(save_dir), name="val_best", plots=False, verbose=False)
    rows = []
    for i, cls in enumerate(metrics.ap_class_index):
        rows.append({"class": metrics.names[int(cls)], "precision": float(metrics.box.p[i]),
                     "recall": float(metrics.box.r[i]), "AP50": float(metrics.box.ap50[i]),
                     "AP50-95": float(metrics.box.ap[i])})
    table = pd.DataFrame(rows)
    table.to_csv(save_dir / "val_per_class.csv", index=False, lineterminator="\n")
    print(table.round(4).to_string(index=False))

    import wandb

    run = logger.run
    run.log({"val_per_class": wandb.Table(dataframe=table)})
    run.summary.update({f"best/AP50/{r['class']}": r["AP50"] for r in rows})
    run.summary.update({"best/mAP50": float(metrics.box.map50), "best/mAP50-95": float(metrics.box.map)})
    run.finish()


if __name__ == "__main__":
    main()
