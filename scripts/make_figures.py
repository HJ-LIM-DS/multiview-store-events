"""README·문서용 그림을 만든다. W&B 공개 리포트 대신, 저장소의 결과 기록과 로컬 학습 기록으로 그린다(GPU 없음).

1. h1_cane_ap50.png : 보조기구 탐지기 7개 학습의 test 지팡이 AP50 (H1). 원래 구조 시드 3개의 범위를 띠로 표시
2. h1_dev_curves.png: 같은 7개 학습의 에폭별 dev mAP50-95 (학습 곡선, WORK_DIR/runs/aid/<실행>/results.csv)
3. h7_latency.png   : 카메라 수에 따른 지연 p95, 동적 배칭 켬/끔 (H7). 실시간 기준 333ms 선

색은 범주형 팔레트를 정해진 순서로 쓰고(색각 이상 검사 통과), 색만으로 구분하지 않도록 범례와 값 글자를 함께 둔다.
실행: uv run python scripts/make_figures.py   (1번·3번은 results/만 있으면 되고, 2번은 학습 기록이 있어야 한다)
출력: docs/figures/*.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from msevents.config import REPO_ROOT, load_paths

OUT = REPO_ROOT / "docs" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # 범주형 1~5번 (정해진 순서)
NEUTRAL, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
FONT_CANDIDATES = ("/mnt/c/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgun.ttf",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
BASE_RUNS = ("원래 구조 시드 0", "원래 구조 시드 1", "원래 구조 시드 2")
MODIFIED = ("P2만", "블록만", "둘 다", "고해상도 (1056)")
LABELS = {"P2만": "P2 층만", "블록만": "strip pooling 블록만", "둘 다": "P2 + 블록 (최종 탐지기)",
          "고해상도 (1056)": "같은 연산량 고해상도 1056"}


def setup_font(path: str | None) -> None:
    """matplotlib에 한글 글꼴을 등록한다(기본 글꼴은 한글이 네모로 나온다)."""
    for p in ([path] if path else []) + list(FONT_CANDIDATES):
        if p and Path(p).exists():
            font_manager.fontManager.addfont(p)
            bold = Path(p).with_name("malgunbd.ttf")  # 맑은 고딕은 굵은 글꼴이 따로 있다
            if bold.exists():
                font_manager.fontManager.addfont(str(bold))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
            break
    else:
        raise SystemExit("한글 글꼴을 찾지 못했습니다. --font 로 경로를 주세요.")
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                         "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 10.5})


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def h1_cane(out: Path) -> None:
    rec = json.loads((REPO_ROOT / "results" / "h1_test.json").read_text(encoding="utf-8"))
    ap = rec["target_ap50"]
    names = list(BASE_RUNS) + list(MODIFIED)
    lo, hi = min(ap[n] for n in BASE_RUNS), max(ap[n] for n in BASE_RUNS)
    mean = ap["원래 구조 3회 평균"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=150)
    style(ax)
    ax.axhspan(lo, hi, color=GRID, alpha=0.7, lw=0)
    ax.axhline(mean, color=TEXT2, lw=1, ls="--")
    ax.text(len(names) - 0.4, hi + 0.012, f"원래 구조 3회 평균 {mean:.3f} (점선)\n회색 띠: 시드 3개 범위", va="bottom",
            ha="left", fontsize=9, color=TEXT2)
    colors = [NEUTRAL] * len(BASE_RUNS) + [SERIES[0]] * len(MODIFIED)
    bars = ax.bar(range(len(names)), [ap[n] for n in names], color=colors, width=0.62, edgecolor="white", lw=2)
    for b, n in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{ap[n]:.3f}", ha="center", fontsize=9.5,
                color=TEXT)
    ticks = ["원래\n시드 0", "원래\n시드 1", "원래\n시드 2", "P2 층만", "블록만", "P2 + 블록\n(최종)", "고해상도\n1056"]
    ax.set_xticks(range(len(names)), ticks)
    ax.set_ylim(0, 0.75)
    ax.set_xlim(-0.6, len(names) + 1.6)
    ax.set_ylabel("test 지팡이 AP50")
    ax.set_title("H1 기각: 구조를 바꾼 탐지기의 test 지팡이 AP50", loc="left")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=NEUTRAL), plt.Rectangle((0, 0), 1, 1, color=SERIES[0])],
              labels=["원래 구조 (YOLO26s, 960)", "구조·입력을 바꾼 조건"], loc="upper left", frameon=False, ncol=2,
              fontsize=9)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def h1_curves(out: Path, runs_dir: Path) -> None:
    rec = json.loads((REPO_ROOT / "results" / "h1_test.json").read_text(encoding="utf-8"))
    groups = [("원래 구조 (시드 3개)", BASE_RUNS)] + [(LABELS[m], (m,)) for m in MODIFIED]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=150)
    style(ax)
    # 5개 계열이라 선 끝 이름표 대신 범례만 둔다(곡선이 거의 겹쳐 이름표가 서로 부딪힌다)
    for color, (label, members) in zip(SERIES, groups):
        for i, name in enumerate(members):
            df = pd.read_csv(runs_dir / rec["conditions"][name] / "results.csv")
            df.columns = [c.strip() for c in df.columns]
            ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], color=color, lw=2 if len(members) == 1 else 1.4,
                    label=label if i == 0 else None)
    ax.set_xlabel("에폭")
    ax.set_ylabel("dev mAP50-95 (휠체어·목발)")
    ax.set_ylim(0.52, 0.74)
    ax.set_xlim(0, 62)
    ax.set_title("보조기구 탐지기 학습 곡선 (dev, 조기 종료 patience 5)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def h7_latency(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=150)
    style(ax)
    ymax = 450
    for color, label, name in ((SERIES[0], "동적 배칭 끔", "nobatch"), (SERIES[1], "동적 배칭 켬", "batch")):
        rec = json.loads((REPO_ROOT / "results" / f"h7_bench_{name}.json").read_text(encoding="utf-8"))
        runs = sorted(rec["runs"], key=lambda r: r["cameras"])
        ok = [r for r in runs if r["p95_ms"] is not None]
        ax.plot([r["cameras"] for r in ok], [min(r["p95_ms"], ymax) for r in ok], color=color, lw=2, marker="o",
                ms=5, label=f"{label} (실시간 최대 {rec['max_realtime_cameras']}대)")
        over = [r for r in runs if r["p95_ms"] is None or r["p95_ms"] > ymax]
        ax.scatter([r["cameras"] for r in over], [ymax - 8] * len(over), color=color, marker="x", s=40, zorder=3)
        best = rec["at_max"]
        ax.annotate(f"{best['cameras']}대", (best["cameras"], best["p95_ms"]), xytext=(9, -4),
                    textcoords="offset points", ha="left", va="top", fontsize=9.5, color=TEXT)
    ax.axhline(333, color=TEXT2, lw=1, ls="--")
    ax.text(1, 340, "실시간 기준: p95 333ms (3 FPS 카메라의 프레임 간격)", fontsize=9, color=TEXT2, va="bottom")
    ax.text(15, ymax - 8, "x: 과부하로 중단 →", fontsize=9, color=TEXT2, ha="right", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax.set_ylim(0, ymax)
    ax.set_xlabel("동시 카메라 수 (로그 눈금)")
    ax.set_ylabel("프레임 지연 p95 (ms)")
    ax.set_title("H7: Triton 동적 배칭과 실시간 처리 카메라 수 (RTX 3060 1장)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", default=None)
    args = parser.parse_args()
    setup_font(args.font)
    OUT.mkdir(parents=True, exist_ok=True)
    h1_cane(OUT / "h1_cane_ap50.png")
    h7_latency(OUT / "h7_latency.png")
    runs_dir = load_paths().work_dir / "runs" / "aid"
    if runs_dir.exists():
        h1_curves(OUT / "h1_dev_curves.png", runs_dir)
    else:
        print(f"학습 기록이 없어 학습 곡선은 건너뜁니다: {runs_dir}")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
