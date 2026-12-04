"""학습형 흡연 판정기(H6)의 기준값·구조·최종 모델을 dev에서 미리 정한 규칙으로 고르고, 규칙 판정기와 비교한다.

규칙(docs/preregistration.md 7.4, 학습 전 등록)
- 기준값: 로짓 -6~8을 균등하게 나눈 141개 후보 가운데 dev 시점별 시간당 오경보가 규칙 판정기의 dev 값 이하인 것 중
  재현율 최대. 동률이면 오경보가 적은 쪽, 그다음 높은 기준값.
- 구조: 시드 3개(0, 1, 2) 재현율 평균이 높은 구조(동률이면 cnn). 최종 모델은 그 구조에서 재현율 최고 시드
  (동률이면 오경보가 적은 쪽, 그다음 낮은 시드).
- 최종 후보 생성기: 같은 오경보 수준에서 dev 재현율이 규칙 판정기보다 높으면 학습형, 같거나 낮으면 규칙.

실행: uv run python scripts/select_smoke_model.py
출력: results/h6_dev_selection.json (선택 기록), WORK_DIR/pred/dev_base_h6/ (고른 모델 점수를 붙인 dev 결과)
"""

from __future__ import annotations

import json
import re
import shutil

import numpy as np
from eval_events import load_items
from tqdm import tqdm

from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import evaluate_clips, summarize
from msevents.pipeline import load_rules
from msevents.smoke_seq import attach_scores

SEEDS = (0, 1, 2)
THRESHOLDS = 1 / (1 + np.exp(-np.linspace(-6, 8, 141)))
BASE_RULES = "configs/rules/mvp.yaml"


def smoking_metrics(items: list[dict], rules: dict) -> dict:
    result = evaluate_clips(items, rules)
    out = {}
    for scope in ("view", "fused"):
        s = summarize(result[scope][0], "smoking")
        out.update({f"{scope}_recall": s["recall"], f"{scope}_fp_per_hour": s["fp_per_hour"],
                    f"{scope}_tp": s["tp"], f"{scope}_n_gt": s["n_gt"], f"{scope}_latency_s": s["latency_median_s"]})
    return out


def pick_threshold(rows: list[dict], max_fp: float) -> dict | None:
    ok = [r for r in rows if r["view_fp_per_hour"] <= max_fp + 1e-9]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["view_recall"], -r["view_fp_per_hour"], r["threshold"]))


def main() -> None:
    paths = load_paths()
    items = load_items(paths, "dev_base")
    preds = [it["pred"] for it in items]
    base = load_rules(BASE_RULES)
    rule = smoking_metrics(items, base)
    max_fp = rule["view_fp_per_hour"]
    print(f"규칙 판정기 dev: 시점별 재현율 {rule['view_recall']:.3f}, 시간당 오경보 {max_fp:.2f}")

    runs = {}
    for arch in ("cnn", "gru"):
        for seed in SEEDS:
            run_dir = paths.work_dir / "smoke_model" / f"{arch}_s{seed}"
            data = np.load(run_dir / "dev_scores.npz")
            coverage = attach_scores(preds, data["clip_id"], data["track"], data["track_index"], data["frame"],
                                     data["score"])
            assert coverage > 0.999, f"{run_dir.name}: 점수가 붙지 않은 트랙 프레임이 있다 ({coverage:.4f})"
            rows = []
            for thr in tqdm(THRESHOLDS, desc=run_dir.name, leave=False):
                rules = {**base, "smoke_source": "learned", "smoke_threshold": float(thr)}
                rows.append({"threshold": float(thr), **smoking_metrics(items, rules)})
            chosen = pick_threshold(rows, max_fp)
            history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
            runs[run_dir.name] = {"arch": arch, "seed": seed, "chosen": chosen, "best_epoch": history["best_epoch"],
                                  "holdout_ap": history["holdout_ap"], "n_params": history["n_params"]}
            c = chosen or {}
            print(f"{run_dir.name}: 기준값 {c.get('threshold', float('nan')):.4f}, "
                  f"시점별 재현율 {c.get('view_recall', float('nan')):.3f}, "
                  f"시간당 오경보 {c.get('view_fp_per_hour', float('nan')):.2f}, 조기 종료용 AP {history['holdout_ap']:.3f}")

    def recall(r):
        return r["chosen"]["view_recall"] if r["chosen"] else 0.0

    mean = {arch: float(np.mean([recall(r) for r in runs.values() if r["arch"] == arch])) for arch in ("cnn", "gru")}
    arch = "cnn" if mean["cnn"] >= mean["gru"] else "gru"
    candidates = [r for r in runs.values() if r["arch"] == arch and r["chosen"]]
    final = max(candidates, key=lambda r: (recall(r), -r["chosen"]["view_fp_per_hour"], -r["seed"]))
    learned_wins = recall(final) > rule["view_recall"]
    decision = {
        "rule": rule, "max_fp_per_hour": max_fp, "runs": runs, "mean_view_recall": mean, "chosen_arch": arch,
        "final_model": f"{final['arch']}_s{final['seed']}", "final_threshold": final["chosen"]["threshold"],
        "candidate_generator": "learned" if learned_wins else "rule",
    }
    print(f"구조별 시드 평균 재현율: cnn {mean['cnn']:.3f}, gru {mean['gru']:.3f} -> {arch}")
    print(f"최종 학습형 모델: {decision['final_model']} (기준값 {decision['final_threshold']:.4f}, "
          f"재현율 {recall(final):.3f}) / 규칙 {rule['view_recall']:.3f} -> 후보 생성기: {decision['candidate_generator']}")

    # 고른 모델의 점수를 붙인 dev 결과를 따로 저장한다 (eval_events.py --pred dev_base_h6 로 전체 평가)
    run_dir = paths.work_dir / "smoke_model" / decision["final_model"]
    data = np.load(run_dir / "dev_scores.npz")
    attach_scores(preds, data["clip_id"], data["track"], data["track_index"], data["frame"], data["score"])
    out_dir = paths.work_dir / "pred" / "dev_base_h6"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pred in preds:
        (out_dir / f"{pred['clip_id']}.json").write_text(json.dumps(pred, separators=(",", ":")), encoding="utf-8")
    shutil.copy(paths.work_dir / "pred" / "dev_base" / "run_info.json", out_dir / "run_info.json")
    record = REPO_ROOT / "results" / "h6_dev_selection.json"
    record.write_text(json.dumps(decision, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"저장: {record}, {out_dir}")
    assert re.fullmatch(r"(cnn|gru)_s\d", decision["final_model"])


if __name__ == "__main__":
    main()
