"""데이터 분할 규칙 테스트."""

import pandas as pd

from msevents.data.splits import assign_splits, find_duplicate_clips


def _clips():
    rows = []

    def add(clip, scenario, no, session, cam, split, size, store="S1"):
        rows.append({"clip_id": clip, "scenario": scenario, "scenario_no": no, "store": store,
                     "session": session, "camera": cam, "official_split": split, "video_bytes": size})

    # 중복: 같은 세션·카메라, 번호만 다르고 크기가 같음 -> 번호 큰 쪽(c2)이 제외되어야 한다
    add("c1", "smoking", 26, "s_dup", "CA", "Training", 100)
    add("c2", "smoking", 27, "s_dup", "CA", "Training", 100)
    # 누수: s_leak 세션이 Training과 Validation 양쪽에 있음 -> Training 쪽(c3) 제외
    add("c3", "smoking", 33, "s_leak", "CA", "Training", 200)
    add("c4", "smoking", 33, "s_leak", "CD", "Validation", 300)
    # 평범한 Training 세션 20개 (각 2개 시점)
    for i in range(20):
        for cam in ("CA", "CB"):
            add(f"t{i}{cam}", "mobility", i, f"m{i}", cam, "Training", 1000 + i)
    return pd.DataFrame(rows)


def test_duplicates():
    assert find_duplicate_clips(_clips()) == {"c2"}


def test_split_rules():
    df = assign_splits(_clips(), cane_sessions={"m0", "m1"}, dev_ratio=0.15, seed=0)
    by = df.set_index("clip_id")
    assert by.loc["c2", "split"] == "excluded" and by.loc["c2", "exclude_reason"] == "duplicate_video"
    assert by.loc["c3", "split"] == "excluded" and by.loc["c3", "exclude_reason"] == "session_in_validation"
    assert by.loc["c4", "split"] == "test"
    # 같은 세션의 시점들은 (제외된 클립을 빼면) 항상 같은 분할에 있어야 한다
    kept = df[df["split"] != "excluded"]
    assert (kept.groupby("session")["split"].nunique() == 1).all()
    # 지팡이 세션은 dev로 가지 않는다
    assert set(df.loc[df["session"].isin(["m0", "m1"]), "split"]) == {"train"}
    # 이동약자 20세션의 15% = 3세션이 dev
    assert df.loc[df["split"] == "dev", "session"].nunique() == 3
