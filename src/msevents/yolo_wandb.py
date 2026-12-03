"""Ultralytics 학습 과정을 W&B에 기록하는 콜백.

Ultralytics에도 W&B 연동이 들어 있지만, 학습 인자를 그대로 올려서 내 컴퓨터의 절대 경로가 섞인다.
그래서 내장 연동은 꺼 둔 채로(Ultralytics 설정 wandb=false), 경로를 지운 설정과 에폭별 지표만 직접 올린다.

Ultralytics는 학습의 정해진 시점마다 등록된 함수(콜백)를 불러 준다.
- on_pretrain_routine_start: 학습 준비를 시작할 때 -> W&B 실행을 연다
- on_fit_epoch_end: 한 에폭의 학습과 검증이 끝났을 때 -> 손실, 검증 지표, 학습률을 올린다
"""

from __future__ import annotations

from msevents.experiment import init_run


class WandbLogger:
    def __init__(self, job_type: str, name: str, extra_config: dict | None = None):
        self.job_type = job_type
        self.name = name
        self.extra_config = extra_config or {}
        self.run = None  # 학습이 시작되면 wandb 실행 객체가 들어간다

    def attach(self, model) -> None:
        """Ultralytics 모델 객체에 콜백을 등록한다."""
        model.add_callback("on_pretrain_routine_start", self.on_pretrain_routine_start)
        model.add_callback("on_fit_epoch_end", self.on_fit_epoch_end)

    def on_pretrain_routine_start(self, trainer) -> None:
        # trainer.args: 학습 인자 전체. init_run이 그 안의 절대 경로를 상대 경로로 바꿔서 올린다.
        self.run = init_run(self.job_type, name=self.name, config={**vars(trainer.args), **self.extra_config})

    def on_fit_epoch_end(self, trainer) -> None:
        logs = {
            **trainer.label_loss_items(trainer.tloss, prefix="train"),  # 학습 손실 (box, cls 등)
            **trainer.metrics,  # 검증 지표 (precision, recall, mAP50, mAP50-95, 검증 손실)
            **trainer.lr,  # 파라미터 그룹별 학습률
        }
        self.run.log({key: float(value) for key, value in logs.items()}, step=trainer.epoch + 1)
