"""데모 영상을 만든다. 최종 데모(--selection)와 세션 하나만 그리는 점검용(--session) 두 가지가 있다.

최종 데모 (약 110초, 한국어 자막, results.md 6장의 규칙으로 고른 test 세션 3개)
  1. 타이틀, 시스템 구조 카드
  2. 교통약자: 6시점 격자. 일반인 회색, 교통약자로 확정된 사람 주황, 보조기구 하늘색, 출입구 구역 노란 선
  3. 흡연: 4시점 격자 + 시점별 학습형 판정기 점수 + 알림이 나면 확대 크롭과 알림 문구
  4. 실패 사례: 입장을 놓친 시점 하나를 크게. 정답 박스(초록)와 예측 트랙(분홍), 시작 시각 타임라인
  5. 결과, 가설, 계획 대비 바뀐 점과 다음 단계 카드
- 화면 글자는 PIL로 그린다(OpenCV 기본 글꼴은 한글을 못 그린다). 글꼴은 Noto Sans KR 등 한글 글꼴 파일을 쓴다.
- 영상은 원본 3 FPS를 6 FPS로 내보내는 2배속이다(실패 사례만 1배속).
- 알림 문구는 msevents.alerts의 틀(판정)에 VLM 인상착의 문장을 붙인 것이다. 시점 융합은 최종 시스템과 같다.
- 인코딩은 imageio-ffmpeg(H.264)로 한다. README용 GIF는 교통약자 장면 일부를 같은 ffmpeg로 줄여 만든다.

실행 (WSL에는 한글 글꼴이 없어 Windows 글꼴을 찾아 쓴다. 다른 환경은 --font 또는 fonts-noto-cjk 설치)
  최종 데모: uv run python scripts/render_demo.py --selection --allow-test   (먼저 scripts/select_demo.py)
  점검용   : uv run python scripts/render_demo.py --pred dev_final --session <세션> --rules configs/rules/final.yaml
출력: WORK_DIR/demo/demo_final.mp4, demo_final.json(구간 시작 시각), check/*.png(점검용 장면), docs/figures/demo.gif
      demo_1_success.mp4(타이틀~흡연), demo_2_failure.mp4(실패 사례), demo_3_results.mp4(결과 카드): 따로 올리는 영상
      점검용은 WORK_DIR/demo/<세션>_<pred>.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from run_pipeline import gt_aids, model_aids, view_zones

from msevents.alerts import aid_label, clock, format_alert
from msevents.bytetrack import iou_matrix
from msevents.config import REPO_ROOT, load_paths
from msevents.event_eval import cluster_events
from msevents.events import FPS
from msevents.mobility import AID_CLASSES, confirm_frame
from msevents.pipeline import load_rules, make_alarms, track_box_at
from msevents.track_eval import gt_person_boxes
from msevents.zones import load_zones

W, H = 1920, 1080
HEADER_H, GRID_H = 110, 720
FOOTER_Y = HEADER_H + GRID_H
OUT_FPS = 6  # 원본 3 FPS의 2배속
ALARM_SHOW = 6  # 알림 띠를 원본 6프레임(2초) 동안 보인다
FONT_CANDIDATES = (
    "/mnt/c/Windows/Fonts/NotoSansKR-VF.ttf",  # WSL에서 Windows 글꼴
    "C:/Windows/Fonts/NotoSansKR-VF.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Ubuntu fonts-noto-cjk
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
)
# 색은 모두 RGB다(영상을 읽자마자 RGB로 바꾼다)
C = {"bg": (16, 18, 22), "panel": (30, 33, 40), "bar": (58, 62, 72), "text": (238, 238, 238), "dim": (165, 170, 180),
     "general": (175, 175, 175), "mobility": (255, 140, 0), "aid": (0, 200, 255), "zone": (255, 220, 0),
     "alarm": (230, 50, 50), "gt": (60, 220, 100), "pred": (240, 80, 240), "ok": (60, 220, 100)}
AID_KO = {"wheelchair": "휠체어", "crutches": "목발·지팡이", "cane": "목발·지팡이"}  # 파이프라인은 목발·지팡이를 구분하지 않는다
KIND_KO = {"entry": "입장 알림", "stop": "정지 알림", "smoking": "흡연 의심 알림"}


# ---------------------------------------------------------------- 글자와 영상 쓰기

def find_font(path: str | None) -> str:
    for p in ([path] if path else []) + list(FONT_CANDIDATES):
        if p and Path(p).exists():
            return p
    raise SystemExit("한글 글꼴 파일을 찾지 못했습니다. --font 로 경로를 주거나 fonts-noto-cjk 를 설치하세요.")


class Texts:
    """프레임 하나에 쓸 글자를 모았다가 PIL로 한 번에 그린다. 프레임마다 PIL 변환을 한 번만 하려고 모아 둔다."""

    def __init__(self, font_path: str):
        self.font_path = font_path
        self._fonts: dict = {}
        self.items: list = []

    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self._fonts:
            f = ImageFont.truetype(self.font_path, size)
            try:
                f.set_variation_by_axes([700 if bold else 450])  # 가변 글꼴이면 굵기 축을 고른다
            except (OSError, AttributeError, ValueError):
                pass  # 가변 글꼴이 아니면 그대로 쓴다
            self._fonts[key] = f
        return self._fonts[key]

    def add(self, xy, text: str, size: int = 26, color=C["text"], bold: bool = False, anchor: str = "la", box=None):
        self.items.append(((int(xy[0]), int(xy[1])), text, size, color, bold, anchor, box))

    def wrap(self, text: str, size: int, width: int, bold: bool = False) -> list[str]:
        """주어진 폭(픽셀)을 넘지 않게 낱말 단위로 줄을 나눈다."""
        font, lines, line = self.font(size, bold), [], ""
        for word in text.split(" "):
            trial = f"{line} {word}".strip()
            if line and font.getlength(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + ([line] if line else [])

    def render(self, canvas: np.ndarray) -> np.ndarray:
        image = Image.fromarray(canvas)
        draw = ImageDraw.Draw(image)
        for xy, text, size, color, bold, anchor, box in self.items:
            font = self.font(size, bold)
            if box is not None:  # 글자 뒤 배경 사각형
                left, top, right, bottom = draw.textbbox(xy, text, font=font, anchor=anchor)
                draw.rectangle((left - 6, top - 4, right + 6, bottom + 4), fill=box)
            draw.text(xy, text, font=font, fill=color, anchor=anchor)
        self.items = []
        return np.asarray(image)


class Writer:
    """프레임을 H.264 MP4로 쓰고, 이름을 준 프레임은 점검용 PNG로도 남긴다."""

    def __init__(self, path: Path, check_dir: Path | None = None):
        import imageio_ffmpeg

        self.path, self.check_dir, self.n = path, check_dir, 0
        # quality=None: imageio-ffmpeg가 자체 -crf를 넣지 않게 하고 아래 output_params의 값을 쓴다
        self.gen = imageio_ffmpeg.write_frames(str(path), (W, H), fps=OUT_FPS, codec="libx264", pix_fmt_in="rgb24",
                                               quality=None, macro_block_size=8,
                                               output_params=["-crf", "20", "-preset", "medium",
                                                              "-movflags", "+faststart"])
        self.gen.send(None)
        if check_dir:
            check_dir.mkdir(parents=True, exist_ok=True)

    def write(self, frame: np.ndarray, repeat: int = 1, snap: str | None = None) -> None:
        data = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
        for _ in range(repeat):
            self.gen.send(data)
        self.n += repeat
        if snap and self.check_dir:
            cv2.imwrite(str(self.check_dir / f"{snap}.png"), frame[:, :, ::-1])

    def close(self) -> None:
        self.gen.close()


class FrameReader:
    """영상을 앞에서부터 한 장씩 읽는다(RGB). 같은 프레임을 다시 달라고 하면 마지막에 읽은 장을 준다."""

    def __init__(self, path: Path):
        self.cap, self.pos, self.last = cv2.VideoCapture(str(path)), -1, None

    def get(self, f: int) -> np.ndarray:
        while self.pos < f:
            ok, image = self.cap.read()
            self.pos += 1
            self.last = image[:, :, ::-1] if ok else np.zeros((1080, 1920, 3), np.uint8)
        return self.last.copy()

    def close(self) -> None:
        self.cap.release()


# ---------------------------------------------------------------- 데이터 읽기

def load_views(paths, pred_name: str, session: str, rules: dict, with_gt: bool = False) -> list[dict]:
    """세션의 시점마다 예측, 보조기구 탐지, 알림, 출입구 구역, (with_gt면) 정답 사람 박스, 영상 읽개를 모은다."""
    pred_dir = paths.work_dir / "pred" / pred_name
    run_info = json.loads((pred_dir / "run_info.json").read_text(encoding="utf-8"))
    clips = pd.read_csv(paths.index / "clips.csv")
    clips = clips[clips["session"] == session].sort_values("camera")
    zones = load_zones(REPO_ROOT / "configs" / "zones" / "entrances.json")
    views = []
    for row in clips.itertuples():
        pred_path = pred_dir / f"{row.clip_id}.json"
        if not pred_path.exists():
            continue
        pred = json.loads(pred_path.read_text(encoding="utf-8"))
        ann = None
        if with_gt or run_info["aids"] == "gt":
            ann = json.loads((paths.annotations / f"{row.clip_id}.json").read_text(encoding="utf-8"))
        if run_info["aids"] == "gt":
            aids = gt_aids(ann)
        else:
            aids = model_aids(paths.work_dir / "aid" / run_info["aids"] / f"{row.clip_id}.npz", run_info["aid_conf"])
        alarms = make_alarms(pred, rules)
        for a in alarms:
            a["view"], a["clip_id"] = row.camera, row.clip_id
        views.append({"camera": row.camera, "clip_id": row.clip_id, "pred": pred, "aids": aids, "alarms": alarms,
                      "zones": view_zones(zones, row._asdict()),
                      "gt": gt_person_boxes(ann["people"]) if with_gt else {},
                      "reader": FrameReader(paths.data_root / row.video_relpath)})
    if not views:
        raise SystemExit(f"{session} 세션의 예측이 {pred_name}에 없습니다.")
    return views


def load_appearance(verify_dir: Path) -> tuple[dict, dict]:
    """흡연 알림 (clip_id, track, frame) -> crop_id, crop_id -> VLM 인상착의 문장. 파일이 없으면 빈 사전."""
    if not (verify_dir / "alerts_vlm.csv").exists():
        return {}, {}
    cand = pd.read_csv(verify_dir / "candidates.csv")
    key = {(r.clip_id, int(r.track), int(r.frame)): r.crop_id for r in cand.itertuples()}
    text = dict(pd.read_csv(verify_dir / "alerts_vlm.csv")[["crop_id", "text"]].itertuples(index=False))
    return key, text


def smoke_logits(view: dict) -> np.ndarray:
    """시점의 프레임별 학습형 흡연 점수(그 프레임에 보이는 트랙 중 최댓값, 로짓). 사람이 없으면 nan."""
    out = np.full(view["pred"]["n_frames"], np.nan)
    for tr in view["pred"]["tracks"].values():
        for f, p in zip(tr["frames"], tr.get("smoke_score", [])):
            if p is None or not 0 <= f < len(out):
                continue
            p = min(max(float(p), 1e-7), 1 - 1e-7)
            out[f] = np.nanmax([out[f], np.log(p / (1 - p))])
    return out


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


# ---------------------------------------------------------------- 그리기 부품

def grid_layout(n: int, area_w: int) -> list[tuple[int, int, int, int]]:
    """시점 n개를 area_w 폭, GRID_H 높이 안에 16:9 타일로 배치한다. [(x, y, 폭, 높이)]"""
    cols = 1 if n == 1 else (2 if n <= 4 else 3)
    rows = int(np.ceil(n / cols))
    tw = area_w // cols
    th = tw * 9 // 16
    if th * rows > GRID_H:
        th = GRID_H // rows
        tw = th * 16 // 9
    return [((i % cols) * tw, (i // cols) * th, tw, th) for i in range(n)]


def person_name(track: dict, tid) -> str:
    gid = track.get("global_id")
    return f"사람 {gid + 1}" if gid is not None else f"#{tid}"


def in_zone(zones: list[np.ndarray], x: float, y: float) -> bool:
    return any(cv2.pointPolygonTest(z.astype(np.float32), (float(x), float(y)), False) >= 0 for z in zones)


def draw_tile(canvas, texts: Texts, view: dict, f: int, rules: dict, rect, focus_track: int | None = None) -> None:
    """시점 하나의 프레임 f를 rect(x, y, 폭, 높이) 자리에 그린다. focus_track을 주면 실패 사례 표시 방식이다."""
    x0, y0, tw, th = rect
    image = view["reader"].get(f)
    s = tw / image.shape[1]
    thick = max(2, round(2 / s))  # 줄인 뒤 약 2픽셀
    labels = []
    for z in view["zones"]:
        cv2.polylines(image, [z.astype(np.int32)], True, C["zone"], thick)
    sel = view["aids"]["frame"] == f
    for box, cls in zip(view["aids"]["box"][sel], view["aids"]["cls"][sel]):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), C["aid"], thick)
        labels.append((x1 * s, y2 * s + 2, AID_KO[AID_CLASSES[int(cls)]], C["aid"], "la"))
    if f in view["gt"]:
        x1, y1, x2, y2 = view["gt"][f].astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), C["gt"], thick * 2)
        labels.append((x2 * s, y1 * s - 4, "정답 라벨", C["gt"], "rd"))
    for tid, tr in view["pred"]["tracks"].items():
        box = track_box_at(tr, f)
        if box is None:
            continue
        x1, y1, x2, y2 = box.astype(int)
        if focus_track is not None:
            focus = int(tid) == focus_track
            cv2.rectangle(image, (x1, y1), (x2, y2), C["pred"] if focus else C["general"], thick * 2 if focus else thick)
            if focus:  # 박스 중심이 출입구 구역 안이면 초록, 밖이면 빨강 (입장 규칙이 보는 점)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(image, (cx, cy), int(9 / s), C["ok"] if in_zone(view["zones"], cx, cy) else C["alarm"], -1)
                labels.append((x1 * s, y1 * s - 4, "예측 트랙", C["pred"], "ld"))
            continue
        confirm = confirm_frame(tr["aid_frames"], rules["min_aid_frames"])
        mobility = confirm is not None and confirm <= f
        color = C["mobility"] if mobility else C["general"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thick * 2 if mobility else thick)
        name = person_name(tr, tid)
        labels.append((x1 * s, y1 * s - 4, f"교통약자 · {name}" if mobility else name, color, "ld"))
    canvas[y0:y0 + th, x0:x0 + tw] = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    size = 16 if tw < 900 else 24
    for lx, ly, text, color, anchor in labels:
        lx = min(max(lx, 2), tw - 2)
        ly = min(max(ly, size + 2), th - 2)
        texts.add((x0 + lx, y0 + ly), text, size, color, bold=True, anchor=anchor, box=(0, 0, 0))
    active = sorted({a["type"] for a in view["alarms"] if a["alarm_frame"] <= f < a["alarm_frame"] + ALARM_SHOW})
    if active and focus_track is None:
        cv2.rectangle(canvas, (x0, y0), (x0 + tw - 1, y0 + 36), C["alarm"], -1)
        texts.add((x0 + 12, y0 + 18), " · ".join(KIND_KO[k] for k in active), 22, bold=True, anchor="lm")
    texts.add((x0 + tw - 10, y0 + th - 8), f"카메라 {view['camera']}", 18 if tw < 900 else 24, anchor="rd",
              box=(0, 0, 0))
    cv2.rectangle(canvas, (x0, y0), (x0 + tw - 1, y0 + th - 1), C["bg"], 2)  # 타일 경계


def draw_header(canvas, texts: Texts, title: str, right: str) -> None:
    canvas[:HEADER_H] = C["panel"]
    texts.add((32, HEADER_H // 2), title, 40, bold=True, anchor="lm")
    texts.add((W - 32, HEADER_H // 2), right, 24, C["dim"], anchor="rm")


def draw_footer(canvas, texts: Texts, subtitle: list[str], alerts: list[str]) -> None:
    """아래 띠: 자막 1~2줄과 최근 알림 기록 3줄."""
    canvas[FOOTER_Y:] = C["bg"]
    for i, line in enumerate(subtitle[:2]):
        texts.add((32, FOOTER_Y + 16 + 42 * i), line, 30 if i == 0 else 26, C["text"] if i == 0 else C["dim"],
                  bold=i == 0)
    texts.add((32, FOOTER_Y + 112), "알림 기록 (다중 시점 융합)", 20, C["dim"])
    if not alerts:
        texts.add((32, FOOTER_Y + 146), "아직 알림 없음", 24, C["dim"])
    for i, line in enumerate(alerts[-3:]):
        texts.add((32, FOOTER_Y + 142 + 34 * i), line, 24, C["alarm"], bold=True)


def alert_text(cluster: dict, views: list[dict], crop_key: dict, appearance: dict, upto: int) -> str:
    """융합된 알림 묶음 하나를 관제자용 문구로 (msevents.alerts.format_alert).

    upto 프레임까지 알림을 낸 시점만 센다. 실제 시스템도 첫 알림을 보낸 뒤 다른 카메라가 동의하면 갱신하므로,
    영상 앞부분에서 나중에 동의할 카메라까지 미리 세지 않게 한다.
    """
    members = sorted(cluster["members"], key=lambda m: (m.get("alarm_frame", m["frame"]), m["view"]))
    members = [m for m in members if m.get("alarm_frame", m["frame"]) <= upto]
    cameras = list(dict.fromkeys(m["view"] for m in members))
    by_cam = {v["camera"]: v for v in views}
    aid, text = None, None
    for m in members:
        if cluster["type"] != "smoking" and aid is None:
            aid = aid_label(by_cam[m["view"]]["pred"]["tracks"][str(m["track"])]["aid_classes"])
        crop = crop_key.get((m["clip_id"], int(m["track"]), int(m["frame"])))
        if cluster["type"] == "smoking" and text is None and crop in appearance:
            text = appearance[crop]
    return format_alert(cluster["type"], cluster["frame"] / FPS, cameras, aid=aid, appearance=text)


def fit_square(image: np.ndarray, side: int) -> np.ndarray:
    """크롭을 정사각형 칸에 비율을 유지해 넣는다(남는 곳은 패널 색)."""
    h, w = image.shape[:2]
    scale = side / max(h, w)
    small = cv2.resize(image, (max(int(w * scale), 1), max(int(h * scale), 1)), interpolation=cv2.INTER_AREA)
    out = np.zeros((side, side, 3), np.uint8)
    out[:] = C["bar"]
    y, x = (side - small.shape[0]) // 2, (side - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


# ---------------------------------------------------------------- 구간

def session_segment(writer: Writer, texts: Texts, views: list[dict], rules: dict, title: str, subtitles,
                    crop_key: dict, appearance: dict, panel=None, snap: str | None = None) -> None:
    """세션 하나를 격자로 재생한다. panel(canvas, texts, f, fused)을 주면 오른쪽 640픽셀에 그린다."""
    n_frames = max(v["pred"]["n_frames"] for v in views)
    fused = cluster_events([a for v in views for a in v["alarms"]], by_identity=rules.get("fusion") == "identity")
    fused.sort(key=lambda c: c["alarm_frame"])
    layout = grid_layout(len(views), 1280 if panel else W)
    snaps = {n_frames // 3: "a", 2 * n_frames // 3: "b"} | {c["alarm_frame"] + 2: f"alarm{i}" for i, c in enumerate(fused)}
    for f in range(n_frames):
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:] = C["bg"]
        draw_header(canvas, texts, title, f"영상 시각 {clock(f / FPS)} · 2배속")
        for v, (x, y, tw, th) in zip(views, layout):
            draw_tile(canvas, texts, v, f, rules, (x, HEADER_H + y, tw, th))
        shown = [c for c in fused if c["alarm_frame"] <= f]
        if panel:
            panel(canvas, texts, f, shown)
        draw_footer(canvas, texts, subtitles(f, fused), [alert_text(c, views, crop_key, appearance, f) for c in shown])
        writer.write(texts.render(canvas), snap=f"{snap}_{snaps[f]}" if snap and f in snaps else None)
    for v in views:
        v["reader"].close()


def make_smoking_panel(views: list[dict], rules: dict, crop_key: dict, verify_dir: Path, missed: list[str]):
    """흡연 장면 오른쪽 패널: 시점별 학습형 점수 막대(로짓)와, 알림이 나면 확대 크롭 두 장."""
    series = {v["camera"]: smoke_logits(v) for v in views}
    thr = logit(rules["smoke_threshold"])
    lo, hi = -4.0, 12.0
    crops: dict = {}

    def crop_images(cluster: dict):
        for m in cluster["members"]:
            cid = crop_key.get((m["clip_id"], int(m["track"]), int(m["frame"])))
            if cid is None:
                continue
            if cid not in crops:
                face = cv2.imread(str(verify_dir / "crops" / f"{cid}.png"))
                person = cv2.imread(str(verify_dir / "crops_person" / f"{cid}.png"))
                crops[cid] = None if face is None or person is None else (face[:, :, ::-1], person[:, :, ::-1])
            if crops[cid] is not None:
                return crops[cid]
        return None

    def panel(canvas, texts: Texts, f: int, shown: list[dict]) -> None:
        x0, y0 = 1280, HEADER_H
        canvas[y0:y0 + GRID_H, x0:] = C["panel"]
        texts.add((x0 + 24, y0 + 18), "시점별 흡연 점수 (관절 시퀀스 GRU)", 24, bold=True)
        bar_x, bar_w = x0 + 150, 400
        tx = bar_x + int((thr - lo) / (hi - lo) * bar_w)
        for i, v in enumerate(views):
            y = y0 + 70 + 50 * i
            val = series[v["camera"]][f] if f < len(series[v["camera"]]) else np.nan
            texts.add((x0 + 24, y + 14), f"카메라 {v['camera']}", 20, anchor="lm")
            cv2.rectangle(canvas, (bar_x, y), (bar_x + bar_w, y + 28), C["bar"], -1)
            if not np.isnan(val):
                w = int(np.clip((val - lo) / (hi - lo), 0, 1) * bar_w)
                cv2.rectangle(canvas, (bar_x, y), (bar_x + w, y + 28), C["alarm"] if val >= thr else C["mobility"], -1)
            if any(a["type"] == "smoking" and a["alarm_frame"] <= f for a in v["alarms"]):
                texts.add((bar_x + bar_w + 10, y + 14), "알림", 20, C["alarm"], bold=True, anchor="lm")
            elif v["camera"] in missed and shown:
                texts.add((bar_x + bar_w + 10, y + 14), "놓침", 20, C["dim"], bold=True, anchor="lm")
            cv2.line(canvas, (tx, y - 4), (tx, y + 32), C["text"], 2)
        texts.add((tx, y0 + 70 + 50 * len(views)), "알림 기준", 18, C["dim"], anchor="ma")
        top = y0 + 110 + 50 * len(views)
        smoking = [c for c in shown if c["type"] == "smoking"]
        images = crop_images(smoking[-1]) if smoking else None
        if images is None:
            texts.add((x0 + 24, top + 20), "알림이 나면 확대 크롭과 알림 문구를 보여 준다.", 22, C["dim"])
            return
        side = 280
        for k, (img, cap) in enumerate(zip(images, ("확대: 얼굴과 손", "인상착의 입력: 사람 전체"))):
            x = x0 + 24 + k * (side + 24)
            canvas[top:top + side, x:x + side] = fit_square(img, side)
            texts.add((x, top + side + 10), cap, 20, C["dim"])

    return panel


def failure_segment(writer: Writer, texts: Texts, paths, pred: str, sel: dict, rules: dict) -> None:
    """입장을 놓친 시점 하나를 1배속으로 크게 보여 주고, 정답 라벨 시작과 예측 트랙 시작을 타임라인에 표시한다."""
    views = load_views(paths, pred, sel["session"], rules, with_gt=True)
    view = next(v for v in views if v["camera"] == sel["camera"])
    for v in views:
        if v is not view:
            v["reader"].close()
    gt, g0 = view["gt"], sel["gt_frame"]
    # 정답 이벤트 시각 ±2초 안에 정답 박스와 겹치는(IoU >= 0.3) 예측 트랙 가운데 가장 먼저 시작한 것
    focus, start = None, None
    for tid, tr in view["pred"]["tracks"].items():
        near = [f for f, b in zip(tr["frames"], tr["boxes"])
                if abs(f - g0) <= 6 and f in gt and iou_matrix(np.asarray([b]), gt[f][None])[0, 0] >= 0.3]
        if near and (start is None or tr["frames"][0] < start):
            focus, start = int(tid), tr["frames"][0]
    track = view["pred"]["tracks"][str(focus)]
    end = min(view["pred"]["n_frames"] - 1, g0 + 30)
    label_start = min(gt)
    lead = (label_start - start) / FPS
    explain = [
        ("놓친 이유", True),
        (f"탐지기는 화면 가장자리에 몸 일부만 보이는 사람을 정답 라벨보다 {lead:.1f}초 먼저 잡았다.", False),
        ("입장 규칙은 트랙의 처음 박스 3개 중 하나의 중심(점)이 출입구 구역 안이어야 한다. 처음 박스들의 중심은 구역 밖(빨강)이었다.", False),
        ("정답 이벤트는 라벨이 처음 붙은 위치(구역 안)에서 만들어져, 예측은 입장을 내지 못했다.", False),
        ("같은 유형", True),
        ("test 시점별 입장 놓침 14건 중 9건이 '트랙이 라벨보다 먼저 시작'이다(dev 16건 중 13건).", False),
        ("다음 단계", True),
        ("입장을 '구역 안쪽으로 일정 거리 들어온 시각'으로 정하고, 구역도 탐지 박스의 첫 위치로 만든다.", False),
    ]
    x_lo, x_hi = 260, W - 80

    def tx(frame: float) -> int:
        return int(x_lo + (x_hi - x_lo) * frame / max(end, 1))

    for f in range(end + 1):
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:] = C["bg"]
        draw_header(canvas, texts, f"실패 사례: 입장을 놓친 장면 (카메라 {view['camera']})",
                    f"영상 시각 {clock(f / FPS)} · 1배속")
        draw_tile(canvas, texts, view, f, rules, (0, HEADER_H, 1280, 720), focus_track=focus)
        canvas[HEADER_H:FOOTER_Y, 1280:] = C["panel"]
        y = HEADER_H + 24
        for text, head in explain:
            if head:
                y += 10
            for line in texts.wrap(text, 24 if head else 21, 590, bold=head):
                texts.add((1304, y), line, 24 if head else 21, C["mobility"] if head else C["text"], bold=head)
                y += 34 if head else 30
        # 타임라인: 정답 라벨(초록)과 예측 트랙(분홍)이 보이는 구간, 처음 박스 3개, 현재 시각
        canvas[FOOTER_Y:] = C["bg"]
        rows = [("정답 라벨", sorted(f2 for f2 in gt if f2 <= end), C["gt"]),
                ("예측 트랙", [f2 for f2 in track["frames"] if f2 <= end], C["pred"])]
        for i, (name, frames, color) in enumerate(rows):
            yy = FOOTER_Y + 40 + 60 * i
            texts.add((32, yy + 14), name, 24, color, bold=True, anchor="lm")
            cv2.rectangle(canvas, (x_lo, yy), (x_hi, yy + 28), C["bar"], -1)
            for f2 in frames:
                cv2.rectangle(canvas, (tx(f2), yy), (tx(f2 + 1), yy + 28), color, -1)
        first3 = track["frames"][:3]
        yy = FOOTER_Y + 100
        cv2.rectangle(canvas, (tx(first3[0]), yy - 4), (tx(first3[-1] + 1), yy + 32), C["alarm"], 3)
        texts.add((tx(first3[0]), yy + 40), "입장 판정에 쓰는 처음 박스 3개: 중심이 구역 밖", 20, C["alarm"])
        texts.add((tx(label_start), FOOTER_Y + 30), f"라벨 시작 {label_start / FPS:.1f}초", 20, C["gt"], anchor="lb")
        cv2.line(canvas, (tx(f), FOOTER_Y + 30), (tx(f), FOOTER_Y + 140), C["text"], 3)
        texts.add((x_lo, FOOTER_Y + 200), "0초", 18, C["dim"], anchor="la")
        texts.add((x_hi, FOOTER_Y + 200), f"{end / FPS:.0f}초", 18, C["dim"], anchor="ra")
        frame = texts.render(canvas)
        writer.write(frame, repeat=2, snap="failure_a" if f == label_start + 1 else None)  # 1배속
    writer.write(frame, repeat=OUT_FPS * 3)  # 마지막 장면 3초 멈춤
    view["reader"].close()


# ---------------------------------------------------------------- 카드

def card(writer: Writer, texts: Texts, draw, seconds: float, snap: str) -> None:
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:] = C["bg"]
    draw(canvas, texts)
    writer.write(texts.render(canvas), repeat=int(seconds * OUT_FPS), snap=snap)


def title_card(canvas, texts: Texts) -> None:
    texts.add((W // 2, 380), "다중 시점 CCTV 매장 이상행동 감지", 72, bold=True, anchor="mm")
    texts.add((W // 2, 480), "무인점포 원격 관제: 매장 안 흡연, 교통약자(휠체어·목발·지팡이)의 입장과 5초 이상 정지", 32,
              C["dim"], anchor="mm")
    texts.add((W // 2, 640), "모든 장면은 학습·튜닝에 쓰지 않은 test 세션에서 최종 시스템이 낸 출력이다.", 28, anchor="mm")
    texts.add((W // 2, 690), "원본은 1920x1080, 3 FPS 영상이다. 영상은 2배속으로 보여 준다(실패 사례는 1배속).", 26, C["dim"],
              anchor="mm")
    texts.add((W // 2, 980), "데이터: AI Hub 실내(편의점, 매장) 사람 이상행동 데이터", 22, C["dim"], anchor="mm")


def architecture_card(canvas, texts: Texts) -> None:
    texts.add((80, 90), "시스템 구조", 48, bold=True)
    boxes = [("입력", "카메라 여러 대가 같은 순간을 찍는다 (3 FPS, 시점 간 ±1프레임)"),
             ("탐지", "사람·관절: YOLO26m-pose (사전학습) / 보조기구: YOLO26s 직접 학습 (P2 층 + strip pooling)"),
             ("추적", "ByteTrack, OSNet 외형 임베딩으로 진열대 뒤에서 끊긴 트랙 재연결"),
             ("시점 간 연결", "외형 임베딩 + 같은 시각에 보인 트랙 → 전역 ID"),
             ("판정", "교통약자: 보조기구 연결 13프레임 게이트 → 입장·5초 정지 / 흡연: 관절 시퀀스 GRU"),
             ("융합·알림", "같은 사람·같은 시각 알림은 1건. 판정 문구 + VLM 인상착의 문장")]
    bw, gap, y = 270, 38, 260
    for i, (head, body) in enumerate(boxes):
        x = 80 + i * (bw + gap)
        cv2.rectangle(canvas, (x, y), (x + bw, y + 330), C["panel"], -1)
        cv2.rectangle(canvas, (x, y), (x + bw, y + 6), C["mobility"], -1)
        texts.add((x + 18, y + 30), head, 30, C["mobility"], bold=True)
        for j, line in enumerate(texts.wrap(body, 22, bw - 36)):
            texts.add((x + 18, y + 90 + 32 * j), line, 22)
        if i < len(boxes) - 1:
            ax = x + bw + 6
            cv2.arrowedLine(canvas, (ax, y + 165), (ax + gap - 12, y + 165), C["dim"], 3, tipLength=0.4)
    texts.add((80, 700), "서빙: Triton Inference Server + TensorRT FP16, 동적 배칭. RTX 3060 한 장에서 3 FPS 카메라 35대를 실시간 처리"
              " (배칭 끔 16대)", 26)
    texts.add((80, 760), "평가: 수치는 모두 dev(학습 데이터에서 뗀 세션)로 고르고, test는 미리 등록한 고정 시스템으로 한 번만 평가", 26)
    texts.add((80, 820), "시점 융합은 판정 단계에서 한다. 바닥 좌표로 맞추는 기하 융합은 렌즈 왜곡과 가림 때문에 대응이 부정확해 쓰지 않았다.",
              22, C["dim"])


def results_card(rows: dict, gate_other: int):
    """결과 카드. 수치는 저장소의 평가 기록(results/events_<pred>.json)에서 읽는다(손으로 옮겨 적지 않는다)."""
    def r(scope, kind):
        return rows[(scope, kind)]

    def other_alarms(scope: str) -> int:  # 정답 인물이 아닌 사람에게 나간 교통약자 알림 수
        return r(scope, "entry")["fp_other"] + r(scope, "stop")["fp_other"]

    def draw(canvas, texts: Texts) -> None:
        texts.add((80, 90), "최종 시스템 test 결과 (한 번 평가, 세션 49개)", 48, bold=True)
        table = [("", "시점별 (카메라 1대)", "다중 시점 융합"),
                 ("흡연 재현율", f"{r('view', 'smoking')['recall']:.3f}", f"{r('fused', 'smoking')['recall']:.3f}"),
                 ("흡연 시간당 오경보", f"{r('view', 'smoking')['fp_per_hour']:.2f}",
                  f"{r('fused', 'smoking')['fp_per_hour']:.2f}"),
                 ("교통약자 입장 재현율", f"{r('view', 'entry')['recall']:.3f}", f"{r('fused', 'entry')['recall']:.3f}"),
                 ("교통약자 정지 (맞힘/정답)", f"{r('view', 'stop')['tp']}/{r('view', 'stop')['n_gt']}",
                  f"{r('fused', 'stop')['tp']}/{r('fused', 'stop')['n_gt']}"),
                 ("일반인 교통약자 확정 / 알림", f"{gate_other}건 / {other_alarms('view')}건",
                  f"- / {other_alarms('fused')}건")]
        xs, y = (80, 760, 1260), 210
        for i, row in enumerate(table):
            if i:
                cv2.line(canvas, (80, y - 12), (1700, y - 12), C["bar"], 1)
            for x, cell in zip(xs, row):
                texts.add((x, y), cell, 34 if i else 28, C["text"] if i else C["dim"], bold=i > 0 and x > 80)
            y += 80
        texts.add((80, y + 20), "MVP 베이스라인 대비: 흡연 융합 오경보 24.2 → 0 (학습형 판정기), 일반인 입장 알림 1 → 0건", 26)
        texts.add((80, y + 70), "교통약자 재현율은 베이스라인과 같다. 놓침은 트랙 시작 시각과 정지 판정 경계에서 생긴다(오류 분석).", 26)
        texts.add((80, y + 120), "95% 신뢰구간과 세부 수치: docs/results.md 4장", 22, C["dim"])

    return draw


def hypotheses_card(canvas, texts: Texts) -> None:
    texts.add((80, 90), "미리 등록한 가설 7개의 test 결과", 48, bold=True)
    rows = [("H1", "보조기구 탐지기 구조 수정(P2 + strip pooling)이 지팡이를 더 잘 찾는다", "기각",
             "지팡이 AP50 0.385 대 원래 0.537. 블록만 넣은 구조가 0.612로 가장 높았다"),
            ("H2", "외형 임베딩 재연결이 트랙 끊김을 줄인다", "지지", "IDF1 0.763 → 0.836, 1명당 조각 2.20 → 1.60"),
            ("H3", "다중 시점 융합이 교통약자를 더 많이 찾는다", "방향만", "융합만 찾음 3건 대 0건, p = 0.25 (정답 20건)"),
            ("H4", "다중 시점 융합이 흡연을 더 많이 찾는다", "방향만", "융합만 찾음 4건 대 0건, p = 0.12"),
            ("H5", "후보 검증기가 재현율을 지키며 오경보를 줄인다", "지지", "소형 분류기: 오경보 26.7 → 0/시간, 재현율 손실 0"),
            ("H6", "학습형 흡연 판정기가 규칙보다 낫다", "지지", "융합 F1 1.000 대 0.800, 시점별 0.952 대 0.845"),
            ("H7", "동적 배칭이 실시간 카메라 수를 늘린다", "지지", "16대 → 35대 (35대는 클라이언트 한계라 하한)")]
    colors = {"기각": C["alarm"], "지지": C["ok"], "방향만": C["mobility"]}
    y = 200
    for h, claim, verdict, evidence in rows:
        texts.add((80, y), h, 30, C["dim"], bold=True)
        texts.add((170, y), claim, 28)
        texts.add((170, y + 40), evidence, 22, C["dim"])
        texts.add((1840, y), verdict, 30, colors[verdict], bold=True, anchor="ra")
        y += 110


def next_card(canvas, texts: Texts) -> None:
    texts.add((80, 90), "계획 대비 바뀐 점과 다음 단계", 48, bold=True)
    changed = ["VLM 역할: 흡연 후보 검증 → 알림의 인상착의 설명. 검증은 소형 분류기가 더 나았고, 최종 판정기는 오경보가 거의 없다",
               "교통약자 확정: 시점 간 증거 합치기 → 시점별 트랙만. 잘못된 시점 간 연결로 일반인이 확정되는 것을 막는다",
               "출입구 구역: 손으로 그리기 → 정답 트랙으로 자동 생성. 오류 분석에서 그 가정이 놓침의 원인으로 드러났다",
               "탐지기 구조 수정은 지팡이 AP를 낮췄다(H1 기각). 대신 클래스 무관 탐지율은 0.76 → 0.81, 이벤트 영향 없음"]
    nxt = ["입장 정의를 트랙 시작 시각에서 떼어 내기 (입장 놓침 14건 중 9건)",
           "같은 사람의 트랙 조각끼리 교통약자 확정 공유 (게이트 놓침 4건, 일반인 알림 0건 유지가 조건)",
           "정지 규칙에 이력 두기 (놓침·오경보가 이동 비율 기준 0.2 근처에 몰림)",
           "탐지기 목표를 '손에 드는 보조기구의 클래스 무관 탐지율'로 바꾸기"]
    y = 190
    for head, items in (("바뀐 점", changed), ("다음 단계 (test를 본 뒤의 분석이라 이번 시스템에는 넣지 않음)", nxt)):
        texts.add((80, y), head, 32, C["mobility"], bold=True)
        y += 56
        for item in items:
            for j, line in enumerate(texts.wrap(item, 26, 1740)):
                texts.add((110, y), ("· " if j == 0 else "  ") + line, 26)
                y += 40
            y += 8
        y += 30


# ---------------------------------------------------------------- 실행

def mobility_subtitles(f: int, fused: list[dict]) -> list[str]:
    entry = next((c["alarm_frame"] for c in fused if c["type"] == "entry"), None)
    stop = next((c["alarm_frame"] for c in fused if c["type"] == "stop"), None)
    if stop is not None and f >= stop:
        return ["5초 넘게 거의 움직이지 않으면 정지 알림을 낸다.",
                "같은 사람이 여러 카메라에서 낸 알림은 전역 ID와 시각으로 묶어 1건으로 보낸다."]
    if entry is not None and f >= entry:
        return ["보조기구가 13프레임(4.3초) 넘게 연결되면 교통약자(주황)로 확정하고, 입장을 알린다.",
                "입장 시각은 출입구 구역(노란 선)에 처음 나타난 때다. 알림은 확정을 기다리느라 몇 초 늦게 나간다."]
    return ["카메라 6대가 같은 순간을 찍는다. 회색은 일반인, 하늘색은 보조기구, 노란 선은 출입구 구역이다.",
            "직원 같은 일반인에게는 알림이 나가지 않아야 한다. 보조기구가 꾸준히 붙은 사람만 교통약자로 확정한다."]


def smoking_subtitles(missed: list[str]):
    def subtitles(f: int, fused: list[dict]) -> list[str]:
        first = next((c["alarm_frame"] for c in fused if c["type"] == "smoking"), None)
        if first is None or f < first:
            return ["같은 흡연 장면을 카메라 4대가 찍었다. 오른쪽은 시점마다 관절 시퀀스로 낸 흡연 점수다.",
                    "점수가 기준선을 넘은 시점이 흡연 의심 알림을 낸다."]
        if f < first + 24:
            miss = ", ".join(missed)
            return [f"카메라 {miss}는 점수가 기준에 못 미쳐 놓쳤지만, 다른 시점이 찾았다.",
                    "여러 시점의 알림은 같은 사람·같은 시각이면 1건으로 묶는다(다중 시점 융합)."]
        return ["알림 문구: 무엇이·언제·어디서는 시스템의 판정으로, 누구는 VLM이 사람 크롭을 보고 쓴 인상착의로.",
                "VLM에게 판정을 맡기지 않는다. 판정을 모르는 VLM이 '음료를 마신다'처럼 반대 문장을 쓰는 일이 있었다."]
    return subtitles


def make_gif(video: Path, start_s: float, seconds: float, out: Path) -> None:
    """MP4의 [start_s, start_s + seconds] 구간을 가로 960, 5 FPS GIF로 줄인다(색 128개 팔레트)."""
    import imageio_ffmpeg

    out.parent.mkdir(parents=True, exist_ok=True)
    vf = ("fps=5,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start_s:.2f}",
                    "-t", f"{seconds:.2f}", "-i", str(video), "-vf", vf, str(out)], check=True)


PARTS = (  # 따로 올릴 영상 3개: (파일 이름, 시작 구간, 끝 구간). 끝이 None이면 영상 끝까지
    ("demo_1_success", "title", "failure"),  # 타이틀, 시스템 구조, 교통약자, 흡연
    ("demo_2_failure", "failure", "results"),  # 실패 사례
    ("demo_3_results", "results", None),  # 결과, 가설, 다음 단계 카드
)


def split_parts(video: Path, starts: dict, seconds: float) -> dict:
    """전체 데모를 성공 사례, 실패 사례, 결과 카드 영상 3개로 자른다.

    구간 경계는 프레임 단위(1/OUT_FPS초)라서, 시작 위치로 이동한 뒤 정해진 프레임 수만큼만 다시 인코딩한다.
    """
    import imageio_ffmpeg

    out = {}
    for name, first, last in PARTS:
        start_s = starts[first]
        end_s = starts[last] if last else seconds
        frames = round((end_s - start_s) * OUT_FPS)
        path = video.with_name(f"{name}.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start_s:.4f}",
                        "-i", str(video), "-frames:v", str(frames), "-c:v", "libx264", "-crf", "20",
                        "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True)
        out[name] = {"file": path.name, "start_s": start_s, "seconds": frames / OUT_FPS,
                     "mb": round(path.stat().st_size / 1e6, 1)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", action="store_true", help="WORK_DIR/demo/selection.json의 세션으로 최종 데모를 만든다")
    parser.add_argument("--pred", help="점검용: 예측 이름")
    parser.add_argument("--session", help="점검용: 세션 하나만 격자로 그린다")
    parser.add_argument("--rules", default="configs/rules/final.yaml")
    parser.add_argument("--font", default=None, help="한글 글꼴 파일 경로")
    parser.add_argument("--gif-seconds", type=float, default=12.0)
    parser.add_argument("--allow-test", action="store_true", help="최종 평가 뒤 데모에만 test 예측을 쓴다")
    args = parser.parse_args()

    paths = load_paths()
    rules = load_rules(args.rules)
    texts = Texts(find_font(args.font))
    out_dir = paths.work_dir / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.selection:
        if not (args.pred and args.session):
            raise SystemExit("--selection 또는 --pred와 --session을 주세요.")
        if args.pred.startswith("test") and not args.allow_test:
            raise SystemExit("test 예측을 그립니다. 최종 평가 뒤라면 --allow-test 를 붙이세요.")
        crop_key, appearance = load_appearance(paths.work_dir / "verify" / f"{args.pred}_learned")
        views = load_views(paths, args.pred, args.session, rules)
        writer = Writer(out_dir / f"{args.session}_{args.pred}.mp4")
        session_segment(writer, texts, views, rules, f"세션 {args.session}", mobility_subtitles, crop_key, appearance)
        writer.close()
        print(f"저장: {writer.path} ({writer.n}프레임)")
        return

    sel = json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))
    pred = sel["pred"]
    if pred.startswith("test") and not args.allow_test:
        raise SystemExit("test 예측을 그립니다. 최종 평가 뒤라면 --allow-test 를 붙이세요.")
    verify_dir = paths.work_dir / "verify" / f"{pred}_learned"
    crop_key, appearance = load_appearance(verify_dir)
    record = json.loads((REPO_ROOT / "results" / f"events_{pred}.json").read_text(encoding="utf-8"))
    rows = {(r["scope"], r["type"]): r for r in record["rows"]}
    video = out_dir / "demo_final.mp4"
    writer = Writer(video, check_dir=out_dir / "check")
    starts = {}

    def mark(name: str) -> None:
        starts[name] = writer.n / OUT_FPS

    mark("title")
    card(writer, texts, title_card, 5, "title")
    mark("architecture")
    card(writer, texts, architecture_card, 9, "architecture")

    mark("mobility")
    views = load_views(paths, pred, sel["mobility"]["session"], rules)
    session_segment(writer, texts, views, rules, "교통약자 입장과 정지 (카메라 6대)", mobility_subtitles, crop_key,
                    appearance, snap="mobility")

    mark("smoking")
    views = load_views(paths, pred, sel["smoking"]["session"], rules)
    missed = sel["smoking"]["missed_views"]
    panel = make_smoking_panel(views, rules, crop_key, verify_dir, missed)
    session_segment(writer, texts, views, rules, "흡연 (카메라 4대)", smoking_subtitles(missed), crop_key, appearance,
                    panel=panel, snap="smoking")

    mark("failure")
    failure_segment(writer, texts, paths, pred, sel["failure"], rules)

    mark("results")
    card(writer, texts, results_card(rows, record["gate"]["other"]), 9, "results")
    mark("hypotheses")
    card(writer, texts, hypotheses_card, 10, "hypotheses")
    mark("next")
    card(writer, texts, next_card, 10, "next")
    writer.close()

    info = {"selection": sel, "fps": OUT_FPS, "seconds": writer.n / OUT_FPS, "segments_start_s": starts}
    info["parts"] = split_parts(video, starts, writer.n / OUT_FPS)
    (out_dir / "demo_final.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    gif = REPO_ROOT / "docs" / "figures" / "demo.gif"
    make_gif(video, starts["mobility"] + 4, args.gif_seconds, gif)
    print(json.dumps(info, ensure_ascii=False))
    print(f"저장: {video} ({writer.n / OUT_FPS:.1f}초), {gif} ({gif.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
