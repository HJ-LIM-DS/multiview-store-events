"""여러 탐지기 학습 설정을 차례대로 돌리는 대기열 실행기.

H1 구조 비교처럼 하나에 10시간 넘게 걸리는 학습을 며칠 동안 이어서 돌릴 때 쓴다.
- 이미 끝난 조건(학습 폴더에 val_per_class.csv가 있음)은 건너뛴다. 그래서 언제 다시 실행해도 이어서 진행한다.
- 중간에 멈춘 조건은 last.pt에서 이어서 학습한다(--resume). 실패하면 정해진 횟수만큼 다시 시도한다.
- 진행 상황은 상태 파일(JSON)에 쓴다. 진행 막대는 scripts/watch_training.py가 이 파일과 로그를 읽어 그린다.
  화면 표시와 학습 실행을 다른 프로세스로 나눠서, 진행 막대 창을 닫거나 오류가 나도 학습에는 영향이 없다.
- .env에 NOTIFY_CMD가 있으면 조건이 끝나거나 실패하거나 멈춘 것 같을 때 그 명령으로 알림을 보낸다
  (명령 뒤에 메시지를 마지막 인자로 붙여 실행한다. 예: 메신저 웹훅을 부르는 스크립트).

실행: uv run python scripts/train_queue.py --queue configs/aid/queue_h1.yaml
상태: WORK_DIR/runs/aid/<대기열 이름>.status.json, 학습 로그: WORK_DIR/logs/train_<조건 이름>.log
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from msevents.config import REPO_ROOT, load_paths

HEARTBEAT_S = 30  # 상태 파일의 생존 신호를 갱신하는 간격
STALL_S = 20 * 60  # 학습 로그가 이 시간 동안 갱신되지 않으면 멈춘 것으로 보고 알린다(학습은 건드리지 않음)


def notify(message: str) -> None:
    """NOTIFY_CMD가 설정되어 있으면 알림을 보낸다. 알림이 실패해도 학습은 계속한다."""
    cmd = os.environ.get("NOTIFY_CMD")
    if not cmd:
        return
    try:
        subprocess.run([*shlex.split(cmd), message], timeout=60, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"알림 실패: {e}")


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Queue:
    """대기열 설정과 상태 파일을 다루는 객체."""

    def __init__(self, queue_file: Path, paths):
        spec = yaml.safe_load(queue_file.read_text(encoding="utf-8"))
        self.title = spec.get("title", queue_file.stem)
        self.runs = []
        for item in spec["runs"]:
            cfg = yaml.safe_load((REPO_ROOT / item["config"]).read_text(encoding="utf-8"))
            self.runs.append({"config": item["config"], "name": cfg["name"], "label": item.get("label", ""),
                              "epochs": cfg["train"]["epochs"], "patience": cfg["train"]["patience"],
                              "est_epoch_min": item.get("est_epoch_min")})
        self.paths = paths
        self.status_file = paths.runs / "aid" / f"{queue_file.stem}.status.json"
        self.status = self._load_status()

    def _load_status(self) -> dict:
        old = json.loads(self.status_file.read_text(encoding="utf-8")) if self.status_file.is_file() else {}
        runs = old.get("runs", {})
        for r in self.runs:
            runs.setdefault(r["name"], {"state": "pending", "attempts": 0})
        return {"title": self.title, "order": [r["name"] for r in self.runs], "runs": runs,
                "meta": {r["name"]: r for r in self.runs}}

    def save(self, **fields) -> None:
        self.status.update(fields, heartbeat=time.time(), runner_pid=os.getpid())
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.status_file)  # 진행 막대 창이 반쯤 쓴 파일을 읽지 않게 한 번에 바꾼다

    def run_dir(self, name: str) -> Path:
        return self.paths.runs / "aid" / name

    def log_file(self, name: str) -> Path:
        return self.paths.work_dir / "logs" / f"train_{name}.log"


def is_done(run_dir: Path) -> bool:
    return (run_dir / "val_per_class.csv").is_file()


def training_finished(log_file: Path) -> bool:
    """학습 에폭은 다 돌았는데 그 뒤의 best.pt 평가에서 멈춘 경우인지 (Ultralytics의 종료 문구로 판단)."""
    from msevents.train_monitor import read_tail

    return "epochs completed in" in read_tail(log_file, 2_000_000)


def run_one(queue: Queue, run: dict, max_retries: int) -> str:
    """조건 하나를 끝날 때까지(또는 재시도를 다 쓸 때까지) 돌린다. 최종 상태를 돌려준다."""
    name, run_dir, log_file = run["name"], queue.run_dir(run["name"]), queue.log_file(run["name"])
    state = queue.status["runs"][name]
    log_file.parent.mkdir(parents=True, exist_ok=True)
    while True:
        cmd = [sys.executable, "scripts/train_aid_detector.py", "--config", run["config"]]
        if (run_dir / "weights" / "best.pt").is_file() and training_finished(log_file):
            cmd.append("--eval-only")  # 학습은 끝났고 마지막 평가만 남은 경우
        elif (run_dir / "weights" / "last.pt").is_file():
            cmd.append("--resume")
        elif run_dir.exists():
            # 첫 에폭을 끝내기 전에 멈춘 폴더. 같은 이름으로 새로 시작하면 Ultralytics가 이름 뒤에 숫자를 붙이므로 치운다.
            run_dir.rename(run_dir.with_name(f"{name}_failed_{datetime.now():%Y%m%d_%H%M%S}"))
        state.update(state="running", attempts=state["attempts"] + 1, started=state.get("started") or stamp(),
                     mode=cmd[-1] if cmd[-1].startswith("--") else "new")
        queue.save(current=name)
        print(f"[{stamp()}] 시작: {name} ({state['mode']}, {state['attempts']}번째 시도)", flush=True)
        with log_file.open("a", encoding="utf-8") as log:
            log.write(f"\n===== {stamp()} 대기열 실행기: {' '.join(cmd)} =====\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
            state["pid"] = proc.pid
            stall_notified = False
            while proc.poll() is None:
                time.sleep(HEARTBEAT_S)
                queue.save()
                idle = time.time() - log_file.stat().st_mtime
                if idle > STALL_S and not stall_notified:
                    notify(f"[학습 대기열] {name}: 학습 출력이 {int(idle // 60)}분째 없습니다. 멈췄는지 확인하세요.")
                    stall_notified = True
                elif idle < STALL_S:
                    stall_notified = False
        state["returncode"] = proc.returncode
        if proc.returncode == 0 and is_done(run_dir):
            state.update(state="done", ended=stamp())
            queue.save()
            print(f"[{stamp()}] 완료: {name}", flush=True)
            notify(f"[학습 대기열] {name} 완료")
            return "done"
        print(f"[{stamp()}] 실패: {name} (종료 코드 {proc.returncode}, 로그 {log_file})", flush=True)
        if state["attempts"] > max_retries:
            state.update(state="failed", ended=stamp())
            queue.save()
            notify(f"[학습 대기열] {name} 실패 (종료 코드 {proc.returncode}). 다음 조건으로 넘어갑니다.")
            return "failed"
        time.sleep(60)  # 일시적인 문제(영상·디스크 읽기 등)가 지나가도록 잠시 쉬었다가 이어서 한다


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True, help="예: configs/aid/queue_h1.yaml")
    parser.add_argument("--max-retries", type=int, default=2, help="조건마다 실패 후 다시 시도할 횟수")
    args = parser.parse_args()

    paths = load_paths()  # .env를 읽는다 (NOTIFY_CMD 포함)
    queue = Queue(REPO_ROOT / args.queue, paths)
    other = queue.status.get("runner_pid")
    if other and other != os.getpid() and Path(f"/proc/{other}").exists() and queue.status.get("active"):
        raise SystemExit(f"같은 대기열 실행기가 이미 돌고 있습니다(pid {other}).")

    def stop(signum, frame):  # 창을 닫거나 Ctrl+C를 누르면 상태를 남기고 끝낸다 (학습은 last.pt에서 이어 갈 수 있다)
        queue.status["runs"].get(queue.status.get("current"), {}).update(state="stopped")
        queue.save(active=False)
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    queue.save(active=True, started=stamp())
    print(f"[{stamp()}] 대기열 시작: {queue.title} ({len(queue.runs)}개 조건)", flush=True)
    try:
        for run in queue.runs:
            state = queue.status["runs"][run["name"]]
            if is_done(queue.run_dir(run["name"])):
                state["state"] = "done"
                queue.save()
                continue
            state["attempts"] = 0 if state["state"] in ("failed", "stopped", "pending") else state["attempts"]
            run_one(queue, run, args.max_retries)
    except KeyboardInterrupt:
        stop(None, None)
    queue.save(active=False, current=None, finished=stamp())
    summary = ", ".join(f"{n} {queue.status['runs'][n]['state']}" for n in queue.status["order"])
    print(f"[{stamp()}] 대기열 끝: {summary}", flush=True)
    notify(f"[학습 대기열] {queue.title} 끝: {summary}")


if __name__ == "__main__":
    main()
