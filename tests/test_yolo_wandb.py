"""W&B 학습 기록 콜백 테스트 (가짜 trainer와 가짜 W&B 실행 객체로 확인한다)."""

from types import SimpleNamespace

from msevents.yolo_wandb import WandbLogger


class FakeRun:
    def __init__(self):
        self.logged = []

    def log(self, data, step):
        self.logged.append((step, data))


def test_logs_each_epoch_once_and_skips_final_best_eval():
    logger = WandbLogger("aid_train", "test")
    logger.run = FakeRun()
    trainer = SimpleNamespace(epoch=0, tloss=None, metrics={"metrics/mAP50(B)": 0.5}, lr={"lr/pg0": 0.01},
                              label_loss_items=lambda loss, prefix: {f"{prefix}/box_loss": 1.0})
    for epoch in range(2):  # 에폭 2번
        trainer.epoch = epoch
        logger.on_train_epoch_start(trainer)
        logger.on_fit_epoch_end(trainer)
    trainer.epoch = 2  # 학습이 끝난 뒤 best.pt 평가: 에폭 번호를 1 올려 콜백을 한 번 더 부른다
    logger.on_fit_epoch_end(trainer)

    assert [step for step, _ in logger.run.logged] == [1, 2]
    assert logger.run.logged[0][1] == {"train/box_loss": 1.0, "metrics/mAP50(B)": 0.5, "lr/pg0": 0.01}
