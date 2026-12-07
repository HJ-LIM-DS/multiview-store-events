"""보조기구(휠체어·목발·지팡이) 탐지기를 학습하고, dev(val)에서 클래스별 성능을 기록한다.

실행: uv run python scripts/train_aid_detector.py --config configs/aid/baseline.yaml
출력: WORK_DIR/runs/aid/<name>/ (가중치, 학습 곡선, val_per_class.csv) + W&B 실행 기록

주의: dev에는 지팡이 세션이 없다(지팡이 학습 세션이 3개뿐이라 모두 학습에 썼다).
      그래서 여기서 나오는 지팡이 성능은 없고, 지팡이는 test 평가(베이스라인·최종 각 1회)에서만 본다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import load_checkpoint

from msevents.aid_models import expand_layer_map, register_ultralytics_modules, transfer_state
from msevents.config import REPO_ROOT, load_paths
from msevents.train_monitor import early_stop_best, read_results
from msevents.yolo_wandb import RUN_ID_FILE, WandbLogger

# 구조 yaml에 적힌 직접 만든 층(StripPool)을 Ultralytics가 찾을 수 있게 등록한다. 학습을 재개할 때도 필요하다.
register_ultralytics_modules()
TRANSFER_FILE = "transfer.json"  # 사전학습 가중치를 몇 개 옮겼는지 기록하는 파일 (학습 폴더 안)


def build_model(model_def: str, weights_path: Path, cfg: dict) -> tuple[YOLO, dict]:
    """구조 정의로 모델을 만들고 사전학습 가중치를 옮긴다. (모델, 옮긴 개수 기록)을 돌려준다.

    - 설정에 transfer가 없으면 Ultralytics 기본 방식(이름과 모양이 같은 텐서만)으로 옮긴다. 원래 구조, 고해상도 조건.
    - transfer가 있으면 설정의 대응표(새 층 번호 -> 원래 층 번호)로 옮긴다. 층을 끼워 넣은 조건(P2, 블록).
      자세한 이유는 msevents.aid_models 설명 참고.
    """
    # 새로 생긴 층의 무작위 초기값도 시드로 고정한다. 학습기는 이 모델의 텐서를 전부 넘겨받으므로,
    # 여기서 고정하지 않으면 같은 시드로 다시 돌려도 새 층의 시작값이 달라진다.
    torch.manual_seed(int(cfg["train"].get("seed", 0)))
    model = YOLO(model_def)
    fresh = {k: v.clone() for k, v in model.model.state_dict().items()}
    model.load(str(weights_path))  # 체크포인트 정보를 모델 객체에 기록하고, 기본 방식으로 한 번 옮긴다
    pretrained, _ = load_checkpoint(str(weights_path))
    old_state = pretrained.float().state_dict()
    transfer = cfg.get("transfer")
    if not transfer:  # 기본 방식: 이름과 모양이 같은 텐서의 개수를 센다
        moved = sum(int(k in old_state and old_state[k].shape == v.shape) for k, v in fresh.items())
        return model, {"method": "ultralytics_default", "total": len(fresh), "transferred": moved}
    branch_map = {int(k): int(v) for k, v in transfer.get("detect_branches", {}).items()} or None
    merged, stats = transfer_state(fresh, old_state, expand_layer_map(transfer["layers"]),
                                   transfer.get("detect_layer"), branch_map)
    model.model.load_state_dict(merged)  # 기본 방식으로 옮긴 값은 버리고, 대응표로 옮긴 값만 남긴다
    return model, {"method": "layer_map", **stats}


def keep_resume_weights(trainer) -> None:
    """이어 학습할 때 last.pt의 가중치를 쓰게 한다.

    build_model의 model.load()가 학습 인자에 pretrained=<사전학습 가중치 경로>를 남기고, 그 값이 last.pt에 저장된다.
    Ultralytics는 이어 학습할 때 학습 인자를 되살린 뒤 pretrained가 경로이면 그 파일을 다시 읽어 모델을 만든다.
    그러면 학습한 가중치 대신 COCO 사전학습 가중치(이름이 같은 360/986개만)가 실린 모델로 이어서 학습하게 된다
    (2026-12-05 재부팅 뒤 이어 학습에서 실제로 일어남: 손실이 처음 학습보다 높게 튐).
    학습 인자를 되살린 직후·모델을 만들기 전에 불리는 이 콜백에서 pretrained를 True로 바꿔 last.pt 가중치를 쓰게 한다.
    """
    trainer.args.pretrained = True


def check_resumed_weights(trainer) -> None:
    """이어 학습 첫 반복 전에, 학습할 모델이 last.pt에서 되살린 EMA 가중치와 같은지 확인한다. 다르면 멈춘다."""
    if trainer.ema is None:
        return
    ema = trainer.ema.ema.state_dict()
    worst = max(float((v.float() - ema[k].float().to(v.device)).abs().max())
                for k, v in trainer.model.state_dict().items() if k in ema and v.is_floating_point())
    print(f"이어 학습 가중치 확인: 학습 모델과 저장된 EMA의 최대 차이 {worst:.2e}", flush=True)
    if worst > 1e-2:
        raise SystemExit("이어 학습 모델이 last.pt 가중치와 다릅니다. 학습을 멈춥니다(체크포인트는 그대로).")


def warmup_epochs(trainer) -> int:
    return math.ceil(trainer.args.warmup_epochs)


def skip_warmup_in_early_stopping(trainer) -> None:
    """워밍업 에폭의 dev 값은 조기 종료의 최고값으로 치지 않는다 (에폭마다 조기 종료 판단 직후에 불리는 콜백).

    사전학습 가중치로 시작하면 1에폭 dev 값이 높게 나왔다가 워밍업 동안 떨어진다.
    Ultralytics 기본 규칙은 이 1에폭 값을 최고로 쳐서, 워밍업 뒤 patience 안에 못 넘으면 학습을 멈춘다
    (2026-12-07 원래 구조 시드1이 이렇게 6에폭에서 멈췄다). 워밍업 에폭이 끝날 때마다 최고값을 0으로 비워,
    워밍업 다음 에폭부터 patience를 센다. best.pt는 이와 별개로 모든 에폭 중 최고 에폭이다.
    """
    if trainer.epoch + 1 <= warmup_epochs(trainer):
        trainer.stopper.best_fitness = 0.0  # 0이면 다음 에폭 값이 무엇이든 최고로 잡힌다


def restore_early_stopping(trainer) -> None:
    """이어 학습할 때 조기 종료 기준을 끊기기 전 학습의 최고 에폭(워밍업 제외)으로 되돌린다.

    Ultralytics는 이어 학습할 때 조기 종료 객체를 새로 만들어, 이어 학습의 첫 에폭을 최고 에폭으로 본다.
    그러면 patience를 끊긴 시점부터 다시 세서, 한 번에 쭉 돌린 학습보다 늦게 멈춘다.
    results.csv에서 워밍업 뒤 dev mAP50-95(Ultralytics 8.4의 기준)가 가장 높은 에폭을 찾아 넣어,
    한 번에 돌린 학습과 같은 에폭에서 멈추게 한다.
    """
    best = early_stop_best(read_results(Path(trainer.csv)), warmup_epochs(trainer))
    if best is None:  # 워밍업 중에 끊겼다: 새 조기 종료 객체 그대로 두면 된다
        return
    trainer.stopper.best_epoch = best["epoch"]
    # results.csv 값은 6자리로 반올림되어 있다. 같은 에폭이면 last.pt에 저장된 반올림 없는 최고값을 쓴다.
    same = trainer.best_fitness and abs(trainer.best_fitness - best["map"]) < 1e-5
    trainer.stopper.best_fitness = trainer.best_fitness if same else best["map"]
    print(f"조기 종료 기준 복원: 워밍업 뒤 최고 {best['epoch']}에폭 mAP50-95 {trainer.stopper.best_fitness:.4f}, "
          f"patience {trainer.args.patience} -> 최고값이 안 바뀌면 {best['epoch'] + trainer.args.patience}에폭 뒤 멈춤",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="예: configs/aid/baseline.yaml")
    parser.add_argument("--smoke", action="store_true", help="코드 점검용: 1에폭, 학습 데이터 일부, W&B 오프라인")
    parser.add_argument("--smoke-fraction", type=float, default=0.02,
                        help="--smoke 에서 쓸 학습 데이터 비율 (GPU 메모리·속도를 미리 잴 때는 0.1 정도)")
    parser.add_argument("--resume", action="store_true",
                        help="멈춘 학습을 같은 폴더의 last.pt에서 이어서 한다 (W&B도 같은 실행에 이어서 기록)")
    parser.add_argument("--eval-only", action="store_true",
                        help="학습은 끝났는데 마지막 best.pt 평가에서 멈춘 경우, 평가만 다시 한다")
    args = parser.parse_args()

    config_path = (REPO_ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.smoke:  # 긴 학습을 띄우기 전에 데이터 읽기, 콜백, 평가, 기록까지 한 바퀴 돌려 본다
        os.environ["WANDB_MODE"] = "offline"
        cfg["name"] += "_smoke"
        cfg["train"].update(epochs=1, fraction=args.smoke_fraction, exist_ok=True)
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
    run_dir = paths.runs / "aid" / cfg["name"]
    id_file = run_dir / RUN_ID_FILE
    run_id = id_file.read_text(encoding="utf-8").strip() if id_file.is_file() else None
    if args.eval_only:
        from msevents.experiment import init_run

        save_dir, wandb_run = run_dir, init_run("aid_train", name=cfg["name"], config=extra_config, run_id=run_id)
    elif args.resume:
        # 학습은 에폭이 끝날 때마다 last.pt에 가중치·옵티마이저 상태·에폭 번호를 저장한다.
        # Ultralytics의 resume은 그 파일에 들어 있는 학습 인자(출력 폴더 포함)를 그대로 되살려 이어서 돈다.
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        logger = WandbLogger("aid_train", name=cfg["name"], extra_config=extra_config, run_id=run_id)
        logger.attach(model)
        model.add_callback("on_pretrain_routine_start", keep_resume_weights)
        model.add_callback("on_train_start", check_resumed_weights)
        model.add_callback("on_train_start", restore_early_stopping)
        model.add_callback("on_fit_epoch_end", skip_warmup_in_early_stopping)
        # patience만은 last.pt에 저장된 값 대신 지금 설정 파일 값을 쓴다(Ultralytics 8.4는 이어 학습 때 patience 변경을 허용).
        # 학습 도중 patience를 바꾼 경우(2026-12-05, 20 -> 5)에도 바뀐 값으로 이어 가기 위해서다.
        model.train(resume=True, patience=cfg["train"]["patience"])
        save_dir, wandb_run = Path(model.trainer.save_dir), logger.run
    else:
        model, transfer_stats = build_model(model_def, paths.weights / cfg["weights"], cfg)
        print(f"사전학습 가중치 옮김: {transfer_stats}")
        extra_config["transfer"] = transfer_stats
        logger = WandbLogger("aid_train", name=cfg["name"], extra_config=extra_config)
        logger.attach(model)
        model.add_callback("on_pretrain_routine_start", lambda trainer: (Path(trainer.save_dir) / TRANSFER_FILE)
                           .write_text(json.dumps(transfer_stats, indent=1), encoding="utf-8"))
        model.add_callback("on_fit_epoch_end", skip_warmup_in_early_stopping)
        model.train(data=str(data_yaml), project=str(paths.runs / "aid"), name=cfg["name"], **cfg["train"])
        save_dir, wandb_run = Path(model.trainer.save_dir), logger.run

    # 학습이 끝나면 가장 좋았던 가중치(best.pt)로 dev를 다시 평가해 클래스별 지표를 남긴다.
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

    run = wandb_run
    run.log({"val_per_class": wandb.Table(dataframe=table)})
    run.summary.update({f"best/AP50/{r['class']}": r["AP50"] for r in rows})
    run.summary.update({"best/mAP50": float(metrics.box.map50), "best/mAP50-95": float(metrics.box.map)})
    run.finish()


if __name__ == "__main__":
    main()
