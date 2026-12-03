"""W&B 실험 기록 도우미.

원칙
- API 키는 파일에서 읽어 환경변수로만 넘긴다. wandb.login()은 키를 ~/.netrc 에 저장하므로 쓰지 않는다.
- 내 컴퓨터의 절대 경로, 호스트명, 사용자명, git 정보, 콘솔 출력은 W&B에 올리지 않는다.
  설정(config)에 섞여 들어오는 경로도 작업 폴더 기준 상대 경로로 바꿔서 올린다.
"""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePath
from typing import Any

from msevents.config import REPO_ROOT, load_paths, read_wandb_key

# "C:/..." 또는 "C:\..." 처럼 Windows 드라이브 문자로 시작하는 경로
_WINDOWS_ABS = re.compile(r"^[A-Za-z]:[\\/]")


def _looks_absolute(text: str) -> bool:
    """문자열이 절대 경로처럼 보이는지 판단한다. ("metrics/mAP50" 같은 이름은 절대 경로가 아니다)"""
    return text.startswith("/") or bool(_WINDOWS_ABS.match(text))


def sanitize(value: Any, roots: list[Path]) -> Any:
    """설정값 안의 절대 경로를 roots 기준 상대 경로로 바꾼다. 어느 root 아래도 아니면 파일 이름만 남긴다.

    dict, list, tuple은 안쪽까지 재귀적으로 처리한다. 경로가 아닌 값은 그대로 둔다.
    """
    if isinstance(value, dict):
        return {key: sanitize(item, roots) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item, roots) for item in value]
    if isinstance(value, PurePath) or (isinstance(value, str) and _looks_absolute(value)):
        text = str(value).replace("\\", "/")
        for root in roots:
            root_text = str(root).replace("\\", "/").rstrip("/") + "/"
            if text.startswith(root_text):
                return text[len(root_text):]
        return PurePath(text).name
    return value


def init_run(
    job_type: str,
    config: dict | None = None,
    name: str | None = None,
    group: str | None = None,
    tags: list[str] | None = None,
    run_id: str | None = None,
):
    """경로·개인정보가 새지 않도록 설정한 wandb 실행(run)을 시작해 돌려준다.

    키 파일이 없으면 offline 모드로 돌고, 나중에 `wandb sync`로 올릴 수 있다.
    run_id를 주면 새 실행을 만들지 않고 그 실행에 이어서 기록한다(멈춘 학습을 재개할 때).
    """
    import wandb  # ml 추가 의존성이라 CPU 전용 환경(CI)에서도 이 모듈을 import할 수 있게 함수 안에서 가져온다

    paths = load_paths()
    key = read_wandb_key()
    if key:
        os.environ["WANDB_API_KEY"] = key
    mode = os.environ.get("WANDB_MODE") or ("online" if key else "offline")

    settings = wandb.Settings(
        console="off",  # 콘솔 출력(절대 경로가 자주 섞인다)을 올리지 않는다
        save_code=False,  # 코드는 GitHub에 있으므로 올리지 않는다
        disable_code=True,
        disable_git=True,  # git 원격 주소, 로컬 저장소 경로를 기록하지 않는다
        disable_job_creation=True,
        x_disable_meta=True,  # 실행 파일 경로, 호스트명, 사용자명, OS 정보 등을 기록하지 않는다
        x_disable_machine_info=True,
    )
    paths.work_dir.mkdir(parents=True, exist_ok=True)
    roots = [paths.work_dir, paths.data_root, REPO_ROOT]
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", "multiview-store-events"),
        job_type=job_type,
        name=name,
        group=group,
        tags=tags,
        config=sanitize(config or {}, roots),
        dir=str(paths.work_dir),  # wandb의 로컬 임시 파일은 작업 폴더 아래 wandb/ 에 생긴다
        mode=mode,
        settings=settings,
        id=run_id,
        resume="allow" if run_id else None,
    )
