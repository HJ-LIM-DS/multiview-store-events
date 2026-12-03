"""W&B에 올리기 전 설정값의 절대 경로를 지우는 규칙 테스트."""

from pathlib import Path

from msevents.experiment import sanitize

ROOTS = [Path("/data/work"), Path("/data/raw")]


def test_paths_under_roots_become_relative():
    assert sanitize("/data/work/runs/exp1/best.pt", ROOTS) == "runs/exp1/best.pt"
    assert sanitize(Path("/data/raw/Training/a.mp4"), ROOTS) == "Training/a.mp4"


def test_other_absolute_paths_keep_only_file_name():
    assert sanitize("/home/someone/secret/model.pt", ROOTS) == "model.pt"
    assert sanitize("E:\\private\\folder\\data.yaml", ROOTS) == "data.yaml"


def test_non_path_values_are_unchanged():
    assert sanitize("metrics/mAP50(B)", ROOTS) == "metrics/mAP50(B)"
    assert sanitize("yolo26m-pose.pt", ROOTS) == "yolo26m-pose.pt"
    assert sanitize(0.25, ROOTS) == 0.25


def test_nested_structures():
    cfg = {"data": "/data/work/datasets/aids.yaml", "list": ["/x/y/z.txt", 3], "sub": {"save_dir": "/data/work/runs"}}
    assert sanitize(cfg, ROOTS) == {"data": "datasets/aids.yaml", "list": ["z.txt", 3], "sub": {"save_dir": "runs"}}
