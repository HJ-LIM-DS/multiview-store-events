"""학습 대기열의 진행 상황을 터미널(CMD 창 등)에 진행 막대로 보여 준다. 읽기만 하고 학습에는 손대지 않는다.

보여 주는 것
- 전체 대기열: 끝난 조건 수, 최대 에폭 기준 남은 시간
- 조건별 상태: 완료(최고 dev 지표, 걸린 시간) / 진행 / 대기 / 실패
- 현재 조건: 에폭 진행 막대, 이번 에폭의 배치 진행 막대(학습·검증), 최근 dev 지표와 추세, 조기 종료 예정 에폭
- 점검: 실행기 생존, 학습 출력 멈춤, 손실 NaN, 에폭 느려짐, GPU 메모리 부족

이 창은 닫아도 학습은 계속된다. 다시 열면 그 시점의 상태를 다시 읽어 보여 준다.
실행: uv run python scripts/watch_training.py --queue configs/aid/queue_h1.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from msevents.config import REPO_ROOT, load_paths
from msevents.train_monitor import (
    bar,
    best_epoch,
    early_stop_epoch,
    format_duration,
    health_warnings,
    last_progress,
    median,
    read_results,
    read_tail,
    run_remaining_s,
)

GREEN, YELLOW, RED, CYAN, BOLD, RESET = "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[36m", "\x1b[1m", "\x1b[0m"
MODE_TEXT = {"new": "새로 시작", "--resume": "last.pt에서 이어서", "--eval-only": "마지막 평가만"}
STATE_TEXT = {"done": f"{GREEN}[완료]{RESET}", "running": f"{CYAN}[진행]{RESET}", "pending": "[대기]",
              "failed": f"{RED}[실패]{RESET}", "stopped": f"{YELLOW}[중단]{RESET}"}


def pad(text: str, width: int) -> str:
    """한글처럼 화면에서 두 칸을 차지하는 글자를 고려해 오른쪽을 공백으로 채운다(열 맞춤)."""
    used = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - used)


def epoch_guesses(queue_file: Path) -> dict[str, float]:
    """대기열 yaml의 est_epoch_min(에폭당 분)을 조건 이름별로 읽는다.

    실행기는 시작할 때 읽은 값을 상태 파일에 남긴다. 학습 도중에 yaml의 어림값을 고쳐도 창에 바로 반영되도록
    화면을 그릴 때마다 yaml을 다시 읽는다. 읽지 못하면 빈 표를 돌려주고, 그때는 상태 파일의 값을 쓴다.
    """
    try:
        spec = yaml.safe_load(queue_file.read_text(encoding="utf-8"))
        out = {}
        for item in spec["runs"]:
            cfg = yaml.safe_load((REPO_ROOT / item["config"]).read_text(encoding="utf-8"))
            if item.get("est_epoch_min"):
                out[cfg["name"]] = float(item["est_epoch_min"])
        return out
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return {}


def gpu_status() -> tuple[float | None, float | None, float | None]:
    """nvidia-smi로 (사용 메모리 GB, 전체 메모리 GB, 사용률 %)를 읽는다. 실패하면 None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True,
                             timeout=10).stdout
        used, total, util = (float(x) for x in out.strip().splitlines()[0].split(","))
        return used / 1024, total / 1024, util
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None, None


def run_summary(rows: list[dict]) -> str:
    best = best_epoch(rows)
    if best is None:
        return ""
    hours = rows[-1]["time_s"]
    return (f"{rows[-1]['epoch']}에폭, 최고 dev mAP50-95 {best['map']:.3f} (mAP50 {best['map50']:.3f}, "
            f"{best['epoch']}에폭), {format_duration(hours)}")


def render(status: dict, paths, now: float, guesses: dict[str, float]) -> list[str]:
    order, runs, meta = status["order"], status["runs"], status["meta"]
    lines = [f"{BOLD}=== {status['title']} ==={RESET}   {datetime.now():%m-%d %H:%M:%S} 갱신", ""]

    # 조건별 결과와 남은 시간 계산
    remaining_total, n_done, current = 0.0, 0, None
    per_run = {name: read_results(paths.runs / "aid" / name / "results.csv") for name in order}
    for name in order:
        st, m, rows = runs[name], meta[name], per_run[name]
        guess = (guesses.get(name) or m.get("est_epoch_min") or 11) * 60
        if st["state"] == "done":
            n_done += 1
        elif st["state"] == "running":
            current = name
            progress = last_progress(read_tail(paths.work_dir / "logs" / f"train_{name}.log"))
            remaining_total += run_remaining_s(rows, progress, m["epochs"], guess)
        elif st["state"] in ("pending", "stopped"):
            remaining_total += run_remaining_s(rows, None, m["epochs"], guess)

    finish = datetime.now() + timedelta(seconds=remaining_total)
    lines.append(f"전체 진행  {bar(n_done / len(order), 36)} {n_done}/{len(order)} 조건 완료")
    lines.append(f"           최대 에폭 기준 남은 시간 {format_duration(remaining_total)} "
                 f"(예상 {finish:%m-%d %H:%M}까지, 조기 종료하면 더 빨리 끝남)")
    lines.append("-" * 96)
    for name in order:
        st, m = runs[name], meta[name]
        extra = ""
        if st["state"] == "done":
            extra = run_summary(per_run[name])
        elif st["state"] == "running":
            extra = f"{MODE_TEXT.get(st.get('mode'), st.get('mode', ''))}, {st.get('attempts', 1)}번째 시도"
        elif st["state"] == "failed":
            extra = f"종료 코드 {st.get('returncode')} - 로그 logs/train_{name}.log 확인"
        lines.append(f"{STATE_TEXT.get(st['state'], st['state'])} {name:<22} {pad(m.get('label', ''), 16)} {extra}")
    lines.append("-" * 96)

    warnings = []
    if current is not None:
        m, rows = meta[current], per_run[current]
        log_path = paths.work_dir / "logs" / f"train_{current}.log"
        progress = last_progress(read_tail(log_path))
        lines.append(f"{BOLD}현재 조건: {current}{RESET} ({m.get('label', '')})")
        done_epochs = rows[-1]["epoch"] if rows else 0
        stop_at = early_stop_epoch(rows, m["epochs"], m["patience"])
        stop_text = f"지금 최고값이 그대로면 {stop_at}에폭에서 조기 종료" if rows else "아직 끝난 에폭 없음"
        lines.append(f"  에폭      {bar(done_epochs / m['epochs'])} {done_epochs}/{m['epochs']} 끝남  ({stop_text})")
        if progress is not None:
            phase = "학습" if progress["phase"] == "train" else "검증"
            frac = progress["batch"] / max(progress["n_batches"], 1)
            left = format_duration(progress.get("remaining_s", float("nan")))
            lines.append(f"  이번 에폭 {bar(frac)} {phase} {progress['batch']}/{progress['n_batches']} 배치"
                         f"  {progress['it_per_s']:.1f}it/s  남은 {left}"
                         + (f"  (에폭 {progress['epoch']})" if "epoch" in progress else ""))
        else:
            lines.append("  이번 에폭 (데이터 준비 중이거나 아직 진행 줄이 없음)")
        if rows:
            last, best = rows[-1], best_epoch(rows)
            trend = ""
            if len(rows) >= 6:
                trend = f"  최근 5에폭 변화 {last['map'] - rows[-6]['map']:+.3f}"
            lines.append(f"  dev 지표  mAP50 {last['map50']:.3f}  mAP50-95 {last['map']:.3f}"
                         f"  (최고 {best['map']:.3f}, {best['epoch']}에폭){trend}")
            lines.append(f"  손실      box {last['box_loss']:.3f}  cls {last['cls_loss']:.3f}"
                         f"  에폭 시간 {format_duration(last['epoch_s'])}"
                         f" (중앙값 {format_duration(median([r['epoch_s'] for r in rows[1:]]))})")
        used, total, util = gpu_status()
        if used is not None:
            lines.append(f"  GPU       {bar(used / total, 20)} 메모리 {used:.1f}/{total:.1f}GB  사용률 {util:.0f}%")
        log_mtime = log_path.stat().st_mtime if log_path.is_file() else None
        warnings = health_warnings(now=now, heartbeat=status.get("heartbeat"), log_mtime=log_mtime, rows=rows,
                                   progress=progress, gpu_used_gb=used, gpu_total_gb=total, running=True)
    elif status.get("finished"):
        lines.append(f"대기열이 끝났습니다 ({status['finished']}).")
    else:
        lines.append("진행 중인 조건이 없습니다. 대기열 실행기가 꺼져 있으면 다시 실행하세요.")
    if any(runs[n]["state"] == "failed" for n in order):
        warnings.append(("error", "실패한 조건이 있습니다. 위 목록의 로그를 확인하세요."))

    lines.append("")
    if warnings:
        for level, text in warnings:
            lines.append(f"{RED if level == 'error' else YELLOW}상태: {text}{RESET}")
    else:
        lines.append(f"{GREEN}상태: 정상{RESET}")
    lines.append("")
    lines.append("이 창은 닫아도 학습은 계속됩니다. 학습을 멈추려면 대기열 실행기 창에서 Ctrl+C를 누르세요.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True, help="예: configs/aid/queue_h1.yaml")
    parser.add_argument("--interval", type=float, default=10, help="화면을 새로 그리는 간격(초)")
    parser.add_argument("--once", action="store_true", help="한 번만 출력하고 끝낸다 (점검용)")
    args = parser.parse_args()

    paths = load_paths()
    queue_file = Path(args.queue) if Path(args.queue).is_absolute() else REPO_ROOT / args.queue
    status_file = paths.runs / "aid" / f"{queue_file.stem}.status.json"
    print("\x1b[2J", end="")  # 처음 한 번 화면 전체를 지운다
    while True:
        if status_file.is_file():
            try:
                lines = render(json.loads(status_file.read_text(encoding="utf-8")), paths, time.time(),
                               epoch_guesses(queue_file))
            # 표시 오류(파일을 쓰는 도중 읽음 등)로 창이 꺼지지 않게 한다. 학습과는 무관하다.
            except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as e:
                lines = [f"상태를 읽는 중 오류: {e!r}"]
        else:
            lines = [f"대기열 상태 파일이 아직 없습니다: {status_file}", "대기열 실행기를 먼저 실행하세요."]
        # 커서를 맨 위로 옮겨 덮어쓰고, 줄 끝과 화면 아래 남은 글자를 지운다 (깜빡임이 적다)
        print("\x1b[H" + "\n".join(line + "\x1b[K" for line in lines) + "\x1b[J", end="", flush=True)
        if args.once:
            print()
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
