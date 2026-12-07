"""학습 진행 상황 읽기(진행 줄 해석, results.csv, 남은 시간, 점검) 테스트."""

import math

from msevents.train_monitor import (
    bar,
    best_epoch,
    early_stop_best,
    early_stop_epoch,
    format_duration,
    health_warnings,
    last_progress,
    parse_progress_line,
    read_results,
    run_remaining_s,
)

TRAIN = "\x1b[K       5/60       7.4G      1.217     0.7183   0.004361         29        960: 29% ━━━╸──── 348/1162 2.0it/s 3:19<6:46"
VAL = "\x1b[K                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 40% ━━── 50/126 5.0it/s 10.0s<15.2s"


def test_parse_train_line():
    p = parse_progress_line(TRAIN)
    assert p["phase"] == "train" and (p["epoch"], p["epochs"]) == (5, 60) and p["gpu_gb"] == 7.4
    assert (p["batch"], p["n_batches"]) == (348, 1162) and p["it_per_s"] == 2.0
    assert p["elapsed_s"] == 199 and p["remaining_s"] == 406


def test_parse_val_line_and_ignore_other_lines():
    p = parse_progress_line(VAL)
    assert p["phase"] == "val" and (p["batch"], p["n_batches"]) == (50, 126) and p["remaining_s"] == 15.2
    assert parse_progress_line("wandb: Synced 3 W&B file(s)") is None


def test_last_progress_uses_latest_and_keeps_epoch_during_val():
    tail = "loading...\n" + TRAIN + "\r" + TRAIN.replace("348/1162", "1162/1162") + "\n" + VAL + "\r"
    p = last_progress(tail)
    assert p["phase"] == "val" and p["epoch"] == 5 and p["batch"] == 50


def test_read_results_epoch_time_and_early_stop(tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text(
        "                  epoch,                  time,train/box_loss,train/cls_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,900,1.2,2.4,0.90,0.60\n2,1500,1.1,0.7,0.92,0.65\n3,2100,1.0,0.6,0.91,0.64\n", encoding="utf-8")
    rows = read_results(csv)
    assert [r["epoch_s"] for r in rows] == [900, 600, 600]
    assert early_stop_epoch(rows, epochs=60, patience=20, warmup=0) == 22  # 최고 2에폭 + 20
    assert early_stop_epoch(rows, epochs=60, patience=20) == 60  # 워밍업(1~3에폭)뿐이면 아직 셀 에폭이 없다
    # 남은 시간: 워밍업(1~3에폭)을 뺀 에폭 시간 중앙값. 워밍업 뒤 에폭이 없으면 어림값 x 남은 57에폭
    assert run_remaining_s(rows, None, 60, epoch_s_guess=999) == 57 * 999
    assert run_remaining_s(rows, None, 60, epoch_s_guess=999, warmup_epochs=1) == 57 * 600


def test_best_epoch_uses_map50_95_and_first_tie():
    rows = [{"epoch": 1, "map50": 0.99, "map": 0.70}, {"epoch": 2, "map50": 0.90, "map": 0.72},
            {"epoch": 3, "map50": 0.95, "map": 0.72}]
    # mAP50이 높아도 mAP50-95가 낮으면 최고가 아니고, 같은 값이면 앞 에폭이 최고다
    assert best_epoch(rows)["epoch"] == 2
    assert early_stop_epoch(rows, epochs=60, patience=5, warmup=0) == 7


def test_early_stop_ignores_warmup_peak():
    # 시드1 실패 사례: 1에폭 값이 높고 워밍업 동안 떨어진 뒤 6에폭까지 못 넘었다
    maps = [0.635, 0.581, 0.588, 0.591, 0.600, 0.630]
    rows = [{"epoch": e, "map50": 0.9, "map": m} for e, m in enumerate(maps, start=1)]
    assert best_epoch(rows)["epoch"] == 1  # best.pt 기준은 모든 에폭
    assert early_stop_best(rows)["epoch"] == 6  # 조기 종료 기준은 워밍업(1~3에폭) 뒤
    assert early_stop_epoch(rows, epochs=60, patience=5) == 11
    assert early_stop_epoch(rows, epochs=60, patience=5, warmup=0) == 6  # 예전 규칙이면 6에폭에서 멈춘다


def test_read_results_continues_time_after_resume(tmp_path):
    csv = tmp_path / "results.csv"
    csv.write_text("epoch,time\n1,900\n2,1500\n3,960\n4,1560\n", encoding="utf-8")  # 3에폭에서 이어 학습
    rows = read_results(csv)
    assert [r["epoch_s"] for r in rows] == [900, 600, 960, 600]
    assert [r["time_s"] for r in rows] == [900, 1500, 2460, 3060]


def test_remaining_counts_partial_epoch():
    rows = [{"epoch": 1, "epoch_s": 900.0}, {"epoch": 2, "epoch_s": 800.0}, {"epoch": 3, "epoch_s": 700.0},
            {"epoch": 4, "epoch_s": 600.0}]
    progress = {"phase": "train", "epoch": 5, "batch": 300, "n_batches": 600}
    # 5에폭이 반쯤: 워밍업 뒤 에폭 시간 600초 기준 남은 300초 + 6~10에폭 5개 x 600초
    assert run_remaining_s(rows, progress, 10, epoch_s_guess=0) == 300 + 5 * 600


def test_bar_and_duration():
    assert bar(0.5, 10) == "[#####.....]" and bar(float("nan"), 4) == "[....]" and bar(2, 4) == "[####]"
    assert format_duration(3 * 3600 + 5 * 60) == "3시간 05분" and format_duration(45) == "45초"


def test_health_warnings():
    rows = [{"epoch": i, "epoch_s": 600.0, "box_loss": 1.0, "cls_loss": 1.0} for i in range(1, 6)]
    ok = health_warnings(now=1000, heartbeat=990, log_mtime=995, rows=rows, progress=None,
                         gpu_used_gb=8, gpu_total_gb=12, running=True)
    assert ok == []
    rows[-1] = {**rows[-1], "epoch_s": 1200.0, "box_loss": math.nan}
    bad = health_warnings(now=2000, heartbeat=1000, log_mtime=1000, rows=rows, progress=None,
                          gpu_used_gb=11.8, gpu_total_gb=12, running=True, stall_s=600, heartbeat_s=120)
    levels = sorted(level for level, _ in bad)
    assert levels == ["error", "error", "error", "warn", "warn"]
