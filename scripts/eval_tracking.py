"""이동약자 클립에서 포즈 캐시의 사람 박스로 ByteTrack 추적을 돌리고, 정답 교통약자 1명 기준 지표를 낸다.

지표 정의는 msevents.track_eval 참고 (탐지 재현율, 트랙 조각 수, IDF1).
test 분할은 사전 등록한 평가(베이스라인 1회, 최종 1회)에서만 쓰므로 --allow-test 없이는 실행하지 않는다.

H2(외형 임베딩 재연결)는 --emb <임베딩 캐시> --relink-sim <기준> --relink-gap <공백> 을 주어 같은 클립으로 비교한다.

실행: uv run python scripts/eval_tracking.py --split dev
출력: WORK_DIR/eval/tracking_<split>_<태그>.csv (클립별 지표) + 요약 출력
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from run_pipeline import load_embeddings
from tqdm import tqdm

from msevents.bytetrack import track_clip
from msevents.config import load_paths
from msevents.pose import load_pose_cache
from msevents.reid import relink_ids
from msevents.track_eval import evaluate_person, gt_person_boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    parser.add_argument("--pose", default="yolo26m-pose_640", help="WORK_DIR/pose/ 아래 캐시 폴더 이름")
    parser.add_argument("--tag", default="bytetrack", help="결과 파일 이름에 붙일 설정 이름")
    parser.add_argument("--high", type=float, default=0.5)
    parser.add_argument("--low", type=float, default=0.1)
    parser.add_argument("--new-track", type=float, default=0.6)
    parser.add_argument("--match-iou", type=float, default=0.2)
    parser.add_argument("--max-lost", type=int, default=10)
    parser.add_argument("--iou", type=float, default=0.5, help="정답과 예측 박스를 짝짓는 IoU 기준")
    parser.add_argument("--max-gap", type=int, default=15, help="무시 구간으로 보는 라벨 공백의 최대 길이(프레임)")
    parser.add_argument("--emb", default=None, help="WORK_DIR/emb/ 아래 임베딩 캐시 이름 (H2 재연결)")
    parser.add_argument("--relink-sim", type=float, default=None, help="재연결 유사도 기준 (주면 재연결)")
    parser.add_argument("--relink-gap", type=int, default=9, help="재연결로 이어 붙일 최대 공백 (프레임)")
    args = parser.parse_args()
    if args.relink_sim is not None and not args.emb:
        raise SystemExit("--relink-sim 은 --emb 와 함께 씁니다.")
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 분할은 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = splits[(splits["split"] == args.split) & (splits["scenario"] == "mobility")]
    tracker_kwargs = {"high": args.high, "low": args.low, "new_track": args.new_track,
                      "match_iou": args.match_iou, "max_lost": args.max_lost}

    rows = []
    for row in tqdm(list(clips.itertuples()), desc=f"추적 평가 ({args.split})"):
        cache_path = paths.pose_cache / args.pose / f"{row.clip_id}.npz"
        if not cache_path.exists():
            continue
        cache = load_pose_cache(cache_path)
        ann = json.loads((paths.annotations / f"{row.clip_id}.json").read_text(encoding="utf-8"))
        ids = track_clip(cache["frame"], cache["box"], cache["score"], int(cache["n_frames"]), **tracker_kwargs)
        if args.relink_sim is not None:
            emb = load_embeddings(paths.work_dir / "emb" / args.emb / f"{row.clip_id}.npz", len(cache["frame"]))
            ids = relink_ids(cache["frame"], ids, emb, args.relink_sim, args.relink_gap)
        result = evaluate_person(gt_person_boxes(ann["people"]), cache["frame"], cache["box"], ids,
                                 iou_threshold=args.iou, max_gap=args.max_gap)
        rows.append({"clip_id": row.clip_id, "session": row.session, "camera": row.camera, **result})

    table = pd.DataFrame(rows)
    out_dir = paths.work_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"tracking_{args.split}_{args.tag}.csv", index=False, lineterminator="\n")

    # 요약: 클립 평균과, 프레임 수를 모두 더해 계산한 전체 IDF1(마이크로 평균)
    idtp, idfp, idfn = table["idtp"].sum(), table["idfp"].sum(), table["idfn"].sum()
    print(f"클립 {len(table)}개 / 캐시 없음 {len(clips) - len(table)}개")
    print(f"탐지 재현율 평균 {table['recall'].mean():.3f}")
    print(f"트랙 조각 수 평균 {table['fragments'].mean():.2f} (중앙값 {table['fragments'].median():.0f}, "
          f"최대 {table['fragments'].max()})")
    print(f"IDF1 클립 평균 {table['idf1'].mean():.3f} / 전체 {2 * idtp / (2 * idtp + idfp + idfn):.3f}")
    print(f"설정: {tracker_kwargs}, iou={args.iou}, max_gap={args.max_gap}, 재연결: "
          f"{'없음' if args.relink_sim is None else (args.emb, args.relink_sim, args.relink_gap)}")


if __name__ == "__main__":
    main()
