"""Ultralytics 학습 과정을 W&B에 기록하는 콜백.

Ultralytics에도 W&B 연동이 들어 있지만, 학습 인자를 그대로 올려서 내 컴퓨터의 절대 경로가 섞인다.
그래서 내장 연동은 꺼 둔 채로(Ultralytics 설정 wandb=false), 경로를 지운 설정과 에폭별 지표만 직접 올린다.

Ultralytics는 학습의 정해진 시점마다 등록된 함수(콜백)를 불러 준다.
- on_pretrain_routine_start: 학습 준비를 시작할 때 -> W&B 실행을 연다
- on_train_epoch_start: 에폭 학습을 시작할 때 -> '에폭 진행 중' 표시
- on_fit_epoch_end: 한 에폭의 학습과 검증이 끝났을 때 -> 손실, 검증 지표, 학습률을 올린다
"""

from __future__ import annotations

from pathlib import Path

from msevents.experiment import init_run

# 학습 폴더에 W&B 실행 ID를 적어 두는 파일. 학습이 멈췄다가 재개되면 이 ID로 같은 실행에 이어서 기록한다.
RUN_ID_FILE = "wandb_run_id.txt"


class WandbLogger:
    def __init__(self, job_type: str, name: str, extra_config: dict | None = None, run_id: str | None = None):
        self.job_type = job_type
        self.name = name
        self.extra_config = extra_config or {}
        self.run_id = run_id  # 재개할 때만 값이 있다
        self.run = None  # 학습이 시작되면 wandb 실행 객체가 들어간다
        self._epoch_running = False

    def attach(self, model) -> None:
        """Ultralytics 모델 객체에 콜백을 등록한다."""
        model.add_callback("on_pretrain_routine_start", self.on_pretrain_routine_start)
        model.add_callback("on_train_epoch_start", self.on_train_epoch_start)
        model.add_callback("on_fit_epoch_end", self.on_fit_epoch_end)

    def on_pretrain_routine_start(self, trainer) -> None:
        # trainer.args: 학습 인자 전체. init_run이 그 안의 절대 경로를 상대 경로로 바꿔서 올린다.
        self.run = init_run(self.job_type, name=self.name, config={**vars(trainer.args), **self.extra_config},
                            run_id=self.run_id)
        # 학습 폴더는 trainer가 만들어 둔 상태다. 재개에 쓸 실행 ID를 남긴다.
        (Path(trainer.save_dir) / RUN_ID_FILE).write_text(self.run.id, encoding="utf-8")

    def on_train_epoch_start(self, trainer) -> None:
        self._epoch_running = True

    def on_fit_epoch_end(self, trainer) -> None:
        # Ultralytics는 학습이 끝난 뒤 best.pt를 평가하고, 에폭 번호를 1 올려 이 콜백을 한 번 더 부른다.
        # 그 값은 에폭 곡선의 한 점이 아니므로 올리지 않는다. best.pt 지표는 학습 스크립트가 따로 평가해 기록한다.
        if not self._epoch_running:
            return
        self._epoch_running = False
        logs = {
            **trainer.label_loss_items(trainer.tloss, prefix="train"),  # 학습 손실 (box, cls 등)
            **trainer.metrics,  # 검증 지표 (precision, recall, mAP50, mAP50-95, 검증 손실)
            **trainer.lr,  # 파라미터 그룹별 학습률
        }
        self.run.log({key: float(value) for key, value in logs.items()}, step=trainer.epoch + 1)
