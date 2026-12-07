"""H1 최종 평가: 보조기구 탐지기 7개 학습의 best.pt로 aids_v2 test의 지팡이 AP50을 잰다(사전 등록 7.1).

- 이미지: aids_v2 test 목록 전체(이동약자·흡연 클립에서 뽑은 프레임, 라벨 없는 이미지는 음성).
- 추론: Ultralytics predict(FP16, 학습 때 입력 크기, 점수 0.001 이상, 최대 300개). 판정 파이프라인의 캐시
  (cache_aid.py)와 같은 입력이다. 학습 중 검증(묶음 패딩 576x992)과는 입력이 조금 달라 dev 표와 바로 비교하지 않는다.
- 짝짓기·AP: Ultralytics 검증과 같은 방식(eval_aid_triton.py의 match, ap_per_class). 지팡이 AP50이 주 지표이고,
  휠체어·목발 AP50·AP50-95도 함께 남긴다.
- 차이 신뢰구간: 세션 단위 짝 부트스트랩 2,000회(시드 0). 한 번 뽑은 세션 묶음을 모든 조건에 똑같이 쓴다.
  비교 짝(test를 보기 전에 정함): 구조를 바꾼 4조건(P2만, 블록만, 둘 다, 고해상도) 각각 - 원래 구조 3회 평균,
  그리고 둘 다 - 고해상도. 원래 구조 기준을 3회 평균으로 하는 것은 7.1의 dev 확인 규칙과 같다.
- 원래 구조 시드 3개의 지팡이 AP50 범위(최대 - 최소)보다 작은 차이는 "구분할 수 없음"으로 적는다.

실행: uv run python scripts/eval_cane_test.py --allow-test
      코드 점검(test를 읽지 않음): uv run python scripts/eval_cane_test.py --check 300 --n-boot 50
출력: results/h1_test.json (조건별 AP, 비교 짝의 차이와 신뢰구간), WORK_DIR/eval/h1_test_stats.npz (이미지별 짝짓기 결과)
      점검 모드는 WORK_DIR/eval/h1_check.json
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
import yaml
from eval_aid_triton import IOUV, iou_matrix, match, read_labels
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from msevents.config import REPO_ROOT, load_paths
from msevents.mobility import AID_CLASSES

CONDITIONS = {  # 조건 이름 -> WORK_DIR/runs/aid/ 아래 학습 폴더 (사전 등록 7.1 표)
    "원래 구조 시드 0": "aid_base_s960",
    "원래 구조 시드 1": "aid_base_s960_seed1",
    "원래 구조 시드 2": "aid_base_s960_seed2",
    "P2만": "aid_p2_s960",
    "블록만": "aid_strip_s960",
    "둘 다": "aid_p2strip_s960",
    "고해상도 (1056)": "aid_base_s1056",
}
BASE = ("원래 구조 시드 0", "원래 구조 시드 1", "원래 구조 시드 2")
BASE_MEAN = "원래 구조 3회 평균"
PAIRS = [("P2만", BASE_MEAN), ("블록만", BASE_MEAN), ("둘 다", BASE_MEAN), ("고해상도 (1056)", BASE_MEAN),
         ("둘 다", "고해상도 (1056)")]
CANE = AID_CLASSES.index("cane")


def image_stats(weights, imgsz: int, images: list, label_dir, batch: int) -> list[dict]:
    """탐지기 하나로 모든 이미지를 추론하고, 이미지마다 짝짓기 결과(tp, conf, pred_cls, target_cls)를 만든다."""
    model = YOLO(str(weights))
    out = []
    for i in tqdm(range(0, len(images), batch), desc=weights.parent.parent.name, mininterval=10):
        paths = images[i:i + batch]
        frames = [cv2.imread(str(p)) for p in paths]
        results = model.predict(frames, imgsz=imgsz, conf=0.001, half=True, max_det=300, verbose=False)
        for p, f, r in zip(paths, frames, results):
            tcls, tbox = read_labels(label_dir / (p.stem + ".txt"), f.shape[:2])
            pcls = r.boxes.cls.cpu().numpy().astype(int)
            pbox = r.boxes.xyxy.cpu().numpy()
            tp = (match(pcls, tcls, iou_matrix(tbox, pbox)) if len(tcls) and len(pcls)
                  else np.zeros((len(pcls), len(IOUV)), dtype=bool))
            out.append({"tp": tp, "conf": r.boxes.conf.cpu().numpy(), "pred_cls": pcls, "target_cls": tcls})
    return out


def class_ap(stats: list[dict], cls: int) -> tuple[float, float]:
    """한 클래스의 (AP50, AP50-95). 그 클래스 정답이 없으면 nan."""
    tp = np.concatenate([s["tp"][s["pred_cls"] == cls] for s in stats])
    conf = np.concatenate([s["conf"][s["pred_cls"] == cls] for s in stats])
    n_gt = sum(int((s["target_cls"] == cls).sum()) for s in stats)
    if n_gt == 0:
        return float("nan"), float("nan")
    if len(conf) == 0:
        return 0.0, 0.0
    res = ap_per_class(tp, conf, np.full(len(conf), cls), np.full(n_gt, cls))
    ap = res[5][0]
    return float(ap[0]), float(ap.mean())


def subset_ap50(stats: list[dict], idx: np.ndarray, cls: int) -> float:
    return class_ap([stats[i] for i in idx], cls)[0]


def with_base_mean(values: dict) -> dict:
    return {**values, BASE_MEAN: float(np.mean([values[b] for b in BASE]))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--check", type=int, default=0,
                        help="코드 점검: dev(val) 앞쪽 N장에서 목발 AP50으로 같은 계산을 한다(test를 읽지 않음)")
    args = parser.parse_args()
    if not args.allow_test and not args.check:
        raise SystemExit("test 분할은 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    root = paths.work_dir / "datasets" / "aids_v2"
    split, target = ("val", AID_CLASSES.index("crutches")) if args.check else ("test", CANE)
    images = [root / p.strip().removeprefix("./") for p in (root / f"{split}.txt").read_text().splitlines() if p.strip()]
    if args.check:
        images = images[:: max(1, len(images) // args.check)][:args.check]
    splits = pd.read_csv(paths.index / "splits.csv").set_index("clip_id")
    clip_of = [p.stem.rsplit("_", 1)[0] for p in images]  # 이미지 이름 = <클립 ID>_<프레임 번호 4자리>
    sessions = [splits.loc[c, "session"] for c in clip_of]
    want = "dev" if args.check else "test"
    assert all(splits.loc[c, "split"] == want for c in set(clip_of)), f"{split} 목록에 다른 분할의 클립이 있습니다"

    stats = {}
    for name, run in CONDITIONS.items():
        run_dir = paths.runs / "aid" / run
        imgsz = int(yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))["imgsz"])
        stats[name] = image_stats(run_dir / "weights" / "best.pt", imgsz, images, root / "labels" / split, args.batch)

    per_condition = {}
    for name, s in stats.items():
        row = {}
        for cls, cname in enumerate(AID_CLASSES):
            ap50, ap = class_ap(s, cls)
            row[cname] = {"AP50": ap50, "AP50-95": ap}
        per_condition[name] = row
    tname = AID_CLASSES[target]
    cane = with_base_mean({name: per_condition[name][tname]["AP50"] for name in CONDITIONS})
    seed_range = float(max(cane[b] for b in BASE) - min(cane[b] for b in BASE))

    # 세션 짝 부트스트랩: 같은 세션 묶음을 모든 조건에 똑같이 쓴다
    by_session: dict[str, list[int]] = {}
    for i, g in enumerate(sessions):
        by_session.setdefault(g, []).append(i)
    keys = sorted(by_session)
    rng = np.random.default_rng(0)
    boot = {name: [] for name in CONDITIONS}
    for _ in tqdm(range(args.n_boot), desc="부트스트랩", mininterval=10):
        idx = np.array([i for k in rng.choice(keys, size=len(keys), replace=True) for i in by_session[k]])
        for name in CONDITIONS:
            boot[name].append(subset_ap50(stats[name], idx, target))
    boot = {k: np.array(v) for k, v in boot.items()}
    boot[BASE_MEAN] = np.mean([boot[b] for b in BASE], axis=0)
    pairs = []
    for a, b in PAIRS:
        d = boot[a] - boot[b]
        d = d[~np.isnan(d)]
        diff = cane[a] - cane[b]
        pairs.append({"a": a, "b": b, "diff": diff, "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                      "distinguishable": bool(abs(diff) >= seed_range)})

    n_cane = int(sum((s["target_cls"] == target).sum() for s in stats["둘 다"]))
    n_cane_sessions = len({sessions[i] for i, s in enumerate(stats["둘 다"]) if (s["target_cls"] == target).any()})
    out = {"split": split, "target_class": tname, "images": len(images), "sessions": len(keys),
           "target_boxes": n_cane, "target_sessions": n_cane_sessions,
           "conditions": CONDITIONS, "per_condition": per_condition, "target_ap50": cane,
           "base_seed_range": seed_range, "pairs": pairs, "n_boot": args.n_boot, "boot_seed": 0}
    out_name = "h1_check" if args.check else "h1_test"
    path = (paths.work_dir / "eval" if args.check else REPO_ROOT / "results") / f"{out_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    arrays = {"image_session": np.array(sessions)}  # 이미지별 결과를 이어 붙이고, 이미지마다 개수를 함께 남긴다
    for name, s in stats.items():
        run = CONDITIONS[name]
        for k in ("tp", "conf", "pred_cls", "target_cls"):
            arrays[f"{run}_{k}"] = np.concatenate([x[k] for x in s])
        arrays[f"{run}_n_pred"] = np.array([len(x["conf"]) for x in s])
        arrays[f"{run}_n_target"] = np.array([len(x["target_cls"]) for x in s])
    (paths.work_dir / "eval").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths.work_dir / "eval" / f"{out_name}_stats.npz", **arrays)
    print(f"이미지 {len(images)}장, 세션 {len(keys)}개, {tname} 박스 {n_cane}개 ({n_cane_sessions}세션)")
    for cond in list(CONDITIONS) + [BASE_MEAN]:
        print(f"  {cond}: {tname} AP50 {cane[cond]:.3f}")
    print(f"원래 구조 시드 범위: {seed_range:.3f}")
    for p in pairs:
        print(f"  {p['a']} - {p['b']}: {p['diff']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]"
              f"{'' if p['distinguishable'] else ' (구분할 수 없음)'}")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
