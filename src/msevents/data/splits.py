"""데이터 분할: train / dev / test (+ 제외 클립).

규칙 (docs/design.md 3장)
1. 중복 제거: 같은 (시나리오, 세션, 카메라)에 시나리오 번호만 다른 클립이 있고 영상 파일 크기까지 같으면
   같은 영상이 두 번 들어간 것으로 보고, 시나리오 번호가 작은 쪽만 남긴다.
2. 누수 제거: 공식 Validation에도 나오는 세션은 Training 쪽 클립을 뺀다.
   같은 세션 = 같은 순간을 다른 카메라로 찍은 것이라, 한쪽에만 두어야 시험 점수가 부풀려지지 않는다.
3. test = 공식 Validation 전체. (튜닝에 쓰지 않는 최종 시험용)
4. dev = 남은 Training 세션 중 약 15%. (시나리오, 지점)별로 층화해 무작위로 뽑는다.
   단, 지팡이가 나오는 세션은 학습 데이터가 너무 적어서 dev로 보내지 않는다.

분할 단위는 언제나 '세션'이다. 같은 세션의 모든 카메라 클립은 같은 쪽으로 간다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def find_duplicate_clips(clips: pd.DataFrame) -> set[str]:
    """번호만 다르고 내용이 같은 클립(나중 번호 쪽)의 clip_id 집합을 돌려준다."""
    duplicates: set[str] = set()
    for _, group in clips.groupby(["scenario", "session", "camera"]):
        if len(group) < 2:
            continue
        group = group.sort_values("scenario_no")
        keep = group.iloc[0]
        for _, row in group.iloc[1:].iterrows():
            if row["video_bytes"] == keep["video_bytes"]:
                duplicates.add(row["clip_id"])
    return duplicates


def assign_splits(
    clips: pd.DataFrame,
    cane_sessions: set[str],
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """clips에 split(train/dev/test/excluded)과 exclude_reason 열을 붙여 돌려준다.

    cane_sessions: 지팡이 라벨이 하나라도 있는 세션 키 집합 (dev에서 제외할 세션)
    """
    df = clips.copy()
    df["exclude_reason"] = ""
    # (시나리오, 세션) 쌍을 문자열 키 하나로 묶는다. 예: "smoking/BU_DYA_08-04_11-53-22"
    # 두 열을 따로 비교하는 것보다 isin() 한 번으로 소속 여부를 판단할 수 있어 간단하다.
    key = df["scenario"] + "/" + df["session"]

    # 1) 중복 영상 제거
    df.loc[df["clip_id"].isin(find_duplicate_clips(df)), "exclude_reason"] = "duplicate_video"

    # 2) 공식 Validation과 겹치는 Training 세션 제거
    val_keys = set(key[df["official_split"] == "Validation"])
    leaked = (df["official_split"] == "Training") & key.isin(val_keys)
    df.loc[leaked & (df["exclude_reason"] == ""), "exclude_reason"] = "session_in_validation"

    # 3) dev 세션 뽑기: (시나리오, 지점)별로 약 dev_ratio 만큼, 지팡이 세션은 후보에서 뺀다
    rng = np.random.default_rng(seed)
    pool = df[(df["official_split"] == "Training") & (df["exclude_reason"] == "")]
    sessions = pool.groupby(["scenario", "session"], as_index=False)["store"].first()
    dev_keys: set[str] = set()
    for (scenario, _store), group in sessions.groupby(["scenario", "store"]):
        candidates = sorted(s for s in group["session"] if s not in cane_sessions)
        n_dev = min(round(len(group) * dev_ratio), len(candidates))  # round()는 정수를 돌려준다
        if n_dev > 0:
            chosen = rng.choice(candidates, size=n_dev, replace=False)
            dev_keys.update(f"{scenario}/{s}" for s in chosen)

    # 4) split 열 채우기 (아래 줄일수록 우선순위가 높다: excluded > test > dev > train)
    df["split"] = "train"
    df.loc[key.isin(dev_keys), "split"] = "dev"
    df.loc[df["official_split"] == "Validation", "split"] = "test"
    df.loc[df["exclude_reason"] != "", "split"] = "excluded"
    return df
