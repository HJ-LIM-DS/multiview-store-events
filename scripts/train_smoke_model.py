"""학습형 흡연 판정기(H6)를 CPU에서 학습하고 dev 트랙의 프레임별 점수를 저장한다.

입력은 scripts/build_smoke_seq.py가 만든 WORK_DIR/smoke_seq/{train,dev}.npz 이다.
- 조기 종료: train 세션의 10%(이름순 목록에서 10번째마다, 시드와 무관)를 떼어 평균 정밀도(AP)로 가장 좋은 에폭을 고른다.
  dev는 학습 중에 보지 않는다. dev는 학습이 끝난 뒤 기준값과 모델을 고를 때만 쓴다(scripts/select_smoke_model.py).
- 프레임이 이어지면 창도 거의 같으므로, 에폭마다 프레임을 2개 중 1개만(시작 위치는 무작위) 쓴다.
- H1 학습이 GPU를 쓰는 동안 돌리므로 GPU를 쓰지 않고, CPU 스레드도 --threads 개로 제한한다.

실행: uv run python scripts/train_smoke_model.py --arch cnn --seed 0
출력: WORK_DIR/smoke_model/<arch>_s<seed>/ model.pt, history.json, dev_scores.npz
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from msevents.config import load_paths
from msevents.smoke_model import ARCHS, average_precision, gather_windows, padded, predict

OBS_COLUMN = 53  # smoke_seq 특징에서 '트랙이 보임' 열


def holdout_sessions(sessions: np.ndarray) -> set[str]:
    """조기 종료용으로 떼어 두는 train 세션: 이름순 목록에서 10번째마다 (시드와 무관하게 고정)."""
    names = sorted(set(sessions.tolist()))
    return set(names[::10])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=sorted(ARCHS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="점검용: 학습 표본 수를 이만큼으로 줄인다")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    paths = load_paths()
    data_dir = paths.work_dir / "smoke_seq"
    out_dir = paths.work_dir / "smoke_model" / f"{args.arch}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = np.load(data_dir / "train.npz")
    x, y = train["x"], train["y"]
    xp = padded(x)
    held = np.isin(train["session"], list(holdout_sessions(train["session"])))
    tr_idx, tr_t = np.nonzero((y != -1) & ~held[:, None])
    ho_idx, ho_t = np.nonzero((y != -1) & held[:, None])
    if args.limit:
        pick = rng.choice(len(tr_t), size=min(args.limit, len(tr_t)), replace=False)
        tr_idx, tr_t = tr_idx[pick], tr_t[pick]
    tr_y = y[tr_idx, tr_t].astype(np.float32)
    ho_y = y[ho_idx, ho_t]
    pos_weight = float((tr_y == 0).sum() / max((tr_y == 1).sum(), 1))
    print(f"학습 표본 {len(tr_t)} (양성 {int(tr_y.sum())}), 조기 종료용 {len(ho_t)} (양성 {int((ho_y == 1).sum())}), "
          f"양성 가중치 {pos_weight:.2f}")

    model = ARCHS[args.arch]()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    run = None
    if not args.no_wandb:
        from msevents.experiment import init_run

        run = init_run("smoke_model", config={**vars(args), "n_params": n_params, "pos_weight": pos_weight},
                       name=f"h6_{args.arch}_s{args.seed}", group="H6", tags=["H6"])

    history, best_ap, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        keep = np.flatnonzero((tr_t + rng.integers(2)) % 2 == 0)  # 프레임 2개 중 1개
        order = rng.permutation(keep)
        total = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            xb = gather_windows(xp, torch.from_numpy(tr_idx[b]).long(), torch.from_numpy(tr_t[b]).long())
            loss = loss_fn(model(xb), torch.from_numpy(tr_y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        ap = average_precision(predict(model, xp, ho_idx, ho_t), ho_y)
        row = {"epoch": epoch, "train_loss": total / len(order), "holdout_ap": ap, "seconds": time.time() - start}
        history.append(row)
        print(json.dumps(row))
        if run is not None:
            run.log(row)
        if ap > best_ap:
            best_ap, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda r: r["holdout_ap"])["epoch"]
    torch.save({"arch": args.arch, "state_dict": best_state, "args": vars(args)}, out_dir / "model.pt")

    # dev: 모든 트랙의 보이는 프레임마다 점수를 낸다 (기준값·모델 선택은 select_smoke_model.py에서)
    dev = np.load(data_dir / "dev.npz")
    d_idx, d_t = np.nonzero(dev["x"][:, :, OBS_COLUMN] > 0.5)
    scores = predict(model, padded(dev["x"]), d_idx, d_t)
    np.savez_compressed(out_dir / "dev_scores.npz", track_index=d_idx, frame=d_t, score=scores.astype(np.float32),
                        clip_id=dev["clip_id"], track=dev["track"])
    summary = {"arch": args.arch, "seed": args.seed, "n_params": n_params, "best_epoch": best_epoch,
               "holdout_ap": best_ap, "pos_weight": pos_weight, "history": history}
    (out_dir / "history.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if run is not None:
        run.summary.update({"best_epoch": best_epoch, "best_holdout_ap": best_ap})
        run.finish()
    print(f"완료: 최고 {best_epoch}에폭, 조기 종료용 AP {best_ap:.3f}, 가중치 {n_params}개 -> {out_dir}")


if __name__ == "__main__":
    main()
