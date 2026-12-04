"""데모 v0: 한 세션의 모든 시점을 격자로 이어 붙이고 추적·보조기구·구역·알림을 그려 MP4로 저장한다.

- 회색 박스: 일반인(교통약자로 확정되지 않은 트랙), 주황 박스: 교통약자로 확정된 트랙
- 하늘색 박스: 보조기구, 노란 사각형: 출입구 구역
- 알림이 나가면 그 시점 위에 3초 동안 띠를 띄우고, 아래 줄에 세션 단위(융합) 알림 기록을 쌓는다.
v0은 화면 글자를 영어로 쓴다(OpenCV 기본 글꼴은 한글을 못 그린다). 최종 데모에서 한국어 자막을 넣는다.

실행: uv run python scripts/render_demo.py --pred dev_base --session BU_DYA_07-19_14-42-10 --rules configs/rules/mvp.yaml
      (정답 보조기구 입력이면 --pred dev_gtaid --rules configs/rules/mvp_gtaid.yaml)
출력: WORK_DIR/demo/<session>_<pred>.mp4
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
from run_pipeline import gt_aids, model_aids, view_zones

from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import cluster_events
from msevents.mobility import AID_CLASSES, confirm_frame
from msevents.pipeline import load_rules, make_alarms
from msevents.zones import load_zones

TILE_W, TILE_H = 640, 360
LABELS = {"entry": "ENTRY", "stop": "STOP 5s", "smoking": "SMOKING?"}
COLORS = {"general": (160, 160, 160), "mobility": (0, 140, 255), "aid": (255, 200, 0), "zone": (0, 255, 255),
          "alarm": (0, 0, 255)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--rules", default=None, help="configs/rules/*.yaml")
    parser.add_argument("--fps", type=float, default=6.0, help="재생 속도 (원본 3 FPS의 2배속이 기본)")
    args = parser.parse_args()

    paths = load_paths()
    rules = load_rules(args.rules)
    pred_dir = paths.work_dir / "pred" / args.pred
    run_info = json.loads((pred_dir / "run_info.json").read_text(encoding="utf-8"))
    clips = pd.read_csv(paths.index / "clips.csv")
    clips = clips[clips["session"] == args.session].sort_values("camera")
    zones = load_zones(REPO_ROOT / "configs" / "zones" / "entrances.json")

    views = []
    for row in clips.itertuples():
        pred_path = pred_dir / f"{row.clip_id}.json"
        if not pred_path.exists():
            continue
        pred = json.loads(pred_path.read_text(encoding="utf-8"))
        if run_info["aids"] == "gt":
            ann = json.loads((paths.annotations / f"{row.clip_id}.json").read_text(encoding="utf-8"))
            aids = gt_aids(ann)
        else:
            aids = model_aids(paths.work_dir / "aid" / run_info["aids"] / f"{row.clip_id}.npz",
                              run_info["aid_conf"])
        alarms = make_alarms(pred, rules)
        for a in alarms:
            a["view"] = row.camera
        # 6시점 x 180프레임을 한꺼번에 풀면 메모리가 6GB를 넘으므로, 시점마다 영상을 열어 두고 한 장씩 읽는다
        capture = cv2.VideoCapture(str(paths.data_root / row.video_relpath))
        views.append({"camera": row.camera, "pred": pred, "aids": aids, "alarms": alarms, "capture": capture,
                      "zones": view_zones(zones, row._asdict())})
    if not views:
        raise SystemExit(f"{args.session} 세션의 예측이 {args.pred}에 없습니다.")

    fused = cluster_events([a for v in views for a in v["alarms"]])
    n_frames = max(v["pred"]["n_frames"] for v in views)
    cols = 3 if len(views) > 4 else 2
    rows = int(np.ceil(len(views) / cols))
    out_dir = paths.work_dir / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.session}_{args.pred}.mp4"
    log_h = 120
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                             (cols * TILE_W, rows * TILE_H + log_h))
    for f in range(n_frames):
        tiles = [draw_view(v, f, rules) for v in views]
        tiles += [np.zeros((TILE_H, TILE_W, 3), np.uint8)] * (rows * cols - len(tiles))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        log = np.zeros((log_h, grid.shape[1], 3), np.uint8)
        cv2.putText(log, f"session {args.session}   t = {f / 3:5.1f}s", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        shown = [c for c in fused if c["alarm_frame"] <= f][-3:]  # 최근 융합 알림 3개
        for i, c in enumerate(shown):
            n_views = len({m["view"] for m in c["members"]})
            text = f"[{c['alarm_frame'] / 3:5.1f}s] {LABELS[c['type']]}  ({n_views} view{'s' if n_views > 1 else ''})"
            cv2.putText(log, text, (10, 58 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLORS["alarm"], 2)
        writer.write(np.vstack([grid, log]))
    writer.release()
    for v in views:
        v["capture"].release()
    print(f"저장: {out_path} ({n_frames}프레임, 알림 {len(fused)}건)")


def draw_view(view: dict, f: int, rules: dict) -> np.ndarray:
    ok, image = view["capture"].read()
    if not ok:
        image = np.zeros((1080, 1920, 3), np.uint8)
    for z in view["zones"]:
        cv2.polylines(image, [z.astype(np.int32)], True, COLORS["zone"], 4)
    aids = view["aids"]
    for box, cls in zip(aids["box"][aids["frame"] == f], aids["cls"][aids["frame"] == f]):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS["aid"], 4)
        cv2.putText(image, AID_CLASSES[int(cls)], (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    COLORS["aid"], 3)
    for tid, tr in view["pred"]["tracks"].items():
        if f not in tr["frames"]:
            continue
        confirm = confirm_frame(tr["aid_frames"], rules["min_aid_frames"])
        is_mobility = confirm is not None and confirm <= f
        x1, y1, x2, y2 = np.asarray(tr["boxes"][tr["frames"].index(f)]).astype(int)
        color = COLORS["mobility"] if is_mobility else COLORS["general"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 5 if is_mobility else 3)
        cv2.putText(image, f"#{tid}", (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    active = [a for a in view["alarms"] if a["alarm_frame"] <= f < a["alarm_frame"] + 9]  # 3초 동안 표시
    if active:
        cv2.rectangle(image, (0, 0), (1920, 110), COLORS["alarm"], -1)
        text = "  ".join(sorted({LABELS[a["type"]] for a in active}))
        cv2.putText(image, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 6)
    tile = cv2.resize(image, (TILE_W, TILE_H))
    cv2.putText(tile, view["camera"], (TILE_W - 70, TILE_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return tile


if __name__ == "__main__":
    main()
