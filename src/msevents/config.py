"""프로젝트 공통 경로 설정.

경로와 비밀값은 코드에 직접 쓰지 않고, 저장소 최상위의 `.env` 파일(커밋되지 않음)에서 읽는다.
이렇게 하면 다른 컴퓨터에서도 `.env`만 바꿔서 같은 코드를 그대로 돌릴 수 있다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 이 파일 위치: <repo>/src/msevents/config.py -> parents[2] 가 저장소 최상위
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    """데이터와 중간 산출물의 위치를 한곳에 모아 둔 객체."""

    data_root: Path  # AI Hub 원본 (Training/, Validation/ 이 들어 있는 폴더)
    work_dir: Path  # 중간 산출물 (저장소 밖에 둔다)

    @property
    def annotations(self) -> Path:
        """클립별로 정리한 라벨(JSON)을 두는 폴더."""
        return self.work_dir / "annotations"

    @property
    def index(self) -> Path:
        """클립 목록표와 분할표(CSV)를 두는 폴더."""
        return self.work_dir / "index"

    @property
    def pose_cache(self) -> Path:
        """사전학습 포즈 모델의 추론 결과를 저장하는 폴더."""
        return self.work_dir / "pose"

    @property
    def datasets(self) -> Path:
        """탐지기 학습용 이미지·라벨(YOLO 형식)을 두는 폴더."""
        return self.work_dir / "datasets"

    @property
    def runs(self) -> Path:
        """학습 실행 결과(가중치, 로그)를 두는 폴더."""
        return self.work_dir / "runs"

    @property
    def weights(self) -> Path:
        """내려받은 사전학습 가중치를 두는 폴더."""
        return self.work_dir / "weights"

    @property
    def bench(self) -> Path:
        """속도·정확도 벤치마크 결과표를 두는 폴더."""
        return self.work_dir / "bench"


def load_paths() -> Paths:
    """`.env`를 읽어 Paths 객체를 만든다. 필수 값이 없으면 바로 알려 준다."""
    load_dotenv(REPO_ROOT / ".env")
    data_root = os.environ.get("DATA_ROOT")
    work_dir = os.environ.get("WORK_DIR")
    if not data_root or not work_dir:
        raise RuntimeError(".env에 DATA_ROOT와 WORK_DIR를 설정하세요 (.env.example 참고).")
    # expanduser(): "~/data" 처럼 쓴 경로의 ~ 를 실제 홈 폴더로 바꾼다.
    return Paths(data_root=Path(data_root).expanduser(), work_dir=Path(work_dir).expanduser())


def read_wandb_key() -> str | None:
    """W&B API 키를 파일에서 읽는다. 키 값은 절대 출력하거나 로그에 남기지 않는다."""
    load_dotenv(REPO_ROOT / ".env")
    key_file = os.environ.get("WANDB_KEY_FILE")
    if not key_file:
        return None
    path = Path(key_file).expanduser()
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8").strip() or None
