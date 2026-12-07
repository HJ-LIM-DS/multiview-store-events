"""학습 대기열의 진행 상황을 읽고 진행 막대로 보여 주기 위한 순수 함수 모음.

학습 프로세스(Ultralytics)가 남기는 세 가지 흔적을 읽는다. 학습 코드에는 손대지 않는다.
- 학습 로그: Ultralytics가 배치마다 덮어쓰는 진행 줄 "  5/60  7.4G ... 960: 29% ━━╸── 348/1162 2.0it/s 3:19<6:46"
  (터미널에서 같은 줄을 덮어쓰려고 줄바꿈 대신 \\r을 쓰므로, \\r과 \\n 모두를 줄 경계로 본다)
- results.csv: 에폭이 끝날 때마다 한 줄씩 붙는 표 (누적 시간, 손실, dev 지표)
- 대기열 상태 파일: scripts/train_queue.py가 쓰는 JSON (조건별 상태, 실행기 생존 신호)

화면을 그리는 부분(scripts/watch_training.py)과 나눠 두어, 이 파일의 함수는 CI에서 GPU 없이 검사한다.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TRAIN_LINE = re.compile(r"^\s*(\d+)/(\d+)\s+([\d.]+)G\s")  # 에폭 5/60, GPU 메모리 7.4G
BATCH = re.compile(r"(\d+)/(\d+)\s+([\d.]+)(it/s|s/it)")  # 348/1162 2.0it/s
TIME = re.compile(r"\s([\d:.]+)s?<([\d:.]+)s?\s*$")  # 3:19<6:46


def parse_clock(text: str) -> float:
    """"3:19", "1:02:03", "0.9" 같은 tqdm 시간 표기를 초로 바꾼다."""
    seconds = 0.0
    for part in text.rstrip("s").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def parse_progress_line(line: str) -> dict | None:
    """Ultralytics 진행 줄 하나를 해석한다. 학습 줄도 검증 줄도 아니면 None.

    반환 예: {"phase": "train", "epoch": 5, "epochs": 60, "gpu_gb": 7.4, "batch": 348, "n_batches": 1162,
             "it_per_s": 2.0, "elapsed_s": 199.0, "remaining_s": 406.0}
    """
    line = ANSI.sub("", line)
    batch = BATCH.search(line)
    if batch is None:
        return None
    rate = float(batch.group(3))
    out = {"batch": int(batch.group(1)), "n_batches": int(batch.group(2)),
           "it_per_s": rate if batch.group(4) == "it/s" else (1.0 / rate if rate > 0 else 0.0)}
    t = TIME.search(line)
    if t:
        out["elapsed_s"], out["remaining_s"] = parse_clock(t.group(1)), parse_clock(t.group(2))
    head = TRAIN_LINE.match(line)
    if head:
        out.update(phase="train", epoch=int(head.group(1)), epochs=int(head.group(2)), gpu_gb=float(head.group(3)))
    elif "Class" in line and "Images" in line:
        out["phase"] = "val"
    else:
        return None
    return out


def last_progress(log_tail: str) -> dict | None:
    """로그 끝부분에서 가장 마지막 진행 줄을 해석한다. 마지막 학습 줄의 에폭 정보는 검증 줄에도 붙여 준다."""
    latest, last_train = None, None
    for line in re.split(r"[\r\n]", log_tail):
        parsed = parse_progress_line(line)
        if parsed is None:
            continue
        latest = parsed
        if parsed["phase"] == "train":
            last_train = parsed
    if latest is not None and latest["phase"] == "val" and last_train is not None:
        latest = {**latest, "epoch": last_train["epoch"], "epochs": last_train["epochs"],
                  "gpu_gb": last_train["gpu_gb"]}
    return latest


def read_tail(path: Path, n_bytes: int = 200_000) -> str:
    """큰 로그 파일의 끝부분만 읽는다 (학습 로그는 수십 MB까지 커진다)."""
    if not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - n_bytes))
        return f.read().decode("utf-8", errors="replace")


def _num(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def read_results(path: Path) -> list[dict]:
    """Ultralytics results.csv를 에폭별 dict 목록으로 읽는다. epoch_s는 그 에폭 하나에 걸린 시간(초).

    time 열은 학습 시작부터의 누적 시간인데, 이어 학습(--resume)하면 Ultralytics가 0부터 다시 센다.
    값이 앞 줄보다 작아지면 이어 학습으로 보고, 그때까지의 시간을 더해 누적 시간(time_s)을 이어 붙인다.
    """
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    out, prev_time, offset = [], 0.0, 0.0
    for r in rows:
        total = _num(r.get("time"))
        if total < prev_time:  # 이어 학습: 시간이 0부터 다시 시작했다
            offset += prev_time
            prev_time = 0.0
        out.append({
            "epoch": int(_num(r.get("epoch"))),
            "time_s": offset + total,
            "epoch_s": total - prev_time,
            "box_loss": _num(r.get("train/box_loss")),
            "cls_loss": _num(r.get("train/cls_loss")),
            "map50": _num(r.get("metrics/mAP50(B)")),
            "map": _num(r.get("metrics/mAP50-95(B)")),
        })
        prev_time = total
    return out


def best_epoch(rows: list[dict]) -> dict | None:
    """Ultralytics가 best.pt를 고르고 조기 종료를 세는 기준(8.4부터 mAP50-95만)이 가장 높은 에폭.

    값이 같으면 앞 에폭이다(Ultralytics는 더 커야만 최고를 바꾼다).
    """
    valid = [r for r in rows if not math.isnan(r["map"])]
    if not valid:
        return None
    return max(valid, key=lambda r: r["map"])


WARMUP_EPOCHS = 3  # Ultralytics 기본 워밍업 에폭 수 (학습 설정에서 바꾸지 않았다)


def early_stop_best(rows: list[dict], warmup: int = WARMUP_EPOCHS) -> dict | None:
    """조기 종료가 기준으로 삼는 최고 에폭. 워밍업 에폭은 빼고 고른다.

    사전학습 가중치로 시작하면 1에폭 dev 값이 높게 나왔다가 워밍업 동안 떨어진다.
    워밍업 에폭을 최고값으로 치면, 워밍업 뒤 몇 에폭 안에 그 값을 못 넘는 순간 학습이 멈춘다
    (2026-12-07 원래 구조 시드1: 1에폭 값을 못 넘어 6에폭에서 멈춤). 그래서 워밍업 뒤 에폭만 센다.
    best.pt는 이와 별개로 모든 에폭 중 최고다(best_epoch).
    """
    return best_epoch([r for r in rows if r["epoch"] > warmup])


def early_stop_epoch(rows: list[dict], epochs: int, patience: int, warmup: int = WARMUP_EPOCHS) -> int:
    """지금의 최고 에폭(워밍업 제외) 뒤로 더 나아지지 않으면 학습이 끝나는 에폭 (최고 에폭 + patience)."""
    best = early_stop_best(rows, warmup)
    if best is None:
        return epochs
    return min(epochs, best["epoch"] + patience)


def median(values: list[float]) -> float:
    values = sorted(v for v in values if not math.isnan(v))
    if not values:
        return float("nan")
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def bar(fraction: float, width: int = 30) -> str:
    """[#########.....] 모양의 글자 진행 막대. 어느 터미널에서도 깨지지 않게 ASCII만 쓴다."""
    fraction = 0.0 if math.isnan(fraction) else min(max(fraction, 0.0), 1.0)
    filled = round(fraction * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


def format_duration(seconds: float) -> str:
    """초를 '3시간 05분', '12분', '40초' 같은 읽기 쉬운 문자열로 바꾼다."""
    if math.isnan(seconds) or seconds < 0:
        return "-"
    seconds = round(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}시간 {minutes:02d}분"
    if minutes:
        return f"{minutes}분 {secs:02d}초" if minutes < 10 else f"{minutes}분"
    return f"{secs}초"


def run_remaining_s(rows: list[dict], progress: dict | None, epochs: int, epoch_s_guess: float,
                    warmup_epochs: int = 3) -> float:
    """현재 조건이 최대 에폭까지 간다고 볼 때 남은 시간(초). 조기 종료하면 이보다 일찍 끝난다.

    에폭 시간은 워밍업이 끝난 에폭들의 중앙값을 쓴다. 워밍업(Ultralytics 기본 3에폭) 동안은 기울기 누적 횟수가
    1부터 늘어나 최적화 단계가 자주 돌아서 느리고, 첫 에폭은 데이터 준비 시간도 들어 있다.
    워밍업 뒤 에폭이 아직 없으면 어림값(epoch_s_guess)을 쓴다.
    """
    after_warmup = [r["epoch_s"] for r in rows if r["epoch"] > warmup_epochs]
    epoch_s = median(after_warmup) if after_warmup else epoch_s_guess
    done = rows[-1]["epoch"] if rows else 0
    current_left = 0.0
    if progress is not None and progress.get("phase") == "train" and progress.get("n_batches"):
        current_left = epoch_s * (1 - progress["batch"] / progress["n_batches"])
        done = max(done, progress["epoch"] - 1)
    return max(0.0, (epochs - done - (1 if current_left else 0)) * epoch_s + current_left)


def health_warnings(*, now: float, heartbeat: float | None, log_mtime: float | None, rows: list[dict],
                    progress: dict | None, gpu_used_gb: float | None, gpu_total_gb: float | None,
                    running: bool, stall_s: float = 600, heartbeat_s: float = 120) -> list[tuple[str, str]]:
    """학습이 잘 되고 있는지 점검해 (수준, 내용) 목록을 돌려준다. 수준은 'error' 또는 'warn'."""
    out: list[tuple[str, str]] = []
    if running and heartbeat is not None and now - heartbeat > heartbeat_s:
        out.append(("error", (f"대기열 실행기의 생존 신호가 {format_duration(now - heartbeat)}째 없습니다. "
                              "실행기 창이 닫혔는지 확인하세요.")))
    if running and log_mtime is not None and now - log_mtime > stall_s:
        out.append(("error", f"학습 출력이 {format_duration(now - log_mtime)}째 없습니다(멈춤 의심)."))
    if rows and (math.isnan(rows[-1]["box_loss"]) or math.isnan(rows[-1]["cls_loss"])):
        out.append(("error", "손실 값이 NaN입니다(학습 발산)."))
    if len(rows) >= 4:
        typical = median([r["epoch_s"] for r in rows[1:-1]])
        if rows[-1]["epoch_s"] > 1.4 * typical:
            out.append(("warn", (f"직전 에폭이 평소보다 느렸습니다({format_duration(rows[-1]['epoch_s'])}, "
                                 f"평소 {format_duration(typical)}). GPU를 쓰는 다른 프로그램을 확인하세요.")))
    if gpu_used_gb is not None and gpu_total_gb and gpu_used_gb > gpu_total_gb - 0.6:
        out.append(("warn", (f"GPU 메모리가 거의 찼습니다({gpu_used_gb:.1f}/{gpu_total_gb:.1f}GB). "
                             "넘치면 시스템 메모리를 써서 크게 느려집니다.")))
    return out
