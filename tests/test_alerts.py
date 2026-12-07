"""알림 문구 만들기(msevents.alerts) 단위 테스트."""

import pytest

from msevents.alerts import aid_label, clock, format_alert


def test_clock():
    assert clock(0) == "00:00"
    assert clock(75.9) == "01:15"  # 초 아래는 버린다
    assert clock(-1) == "00:00"


def test_aid_label_merges_crutches_and_cane():
    assert aid_label({}) is None
    assert aid_label({"wheelchair": 5, "crutches": 1}) == "휠체어"
    # 목발과 지팡이는 파이프라인에서 구분하지 않으므로 합쳐서 센다
    assert aid_label({"wheelchair": 3, "crutches": 2, "cane": 2}) == "목발·지팡이"
    assert aid_label({"cane": 1}) == "목발·지팡이"


def test_format_alert_smoking_with_appearance():
    text = format_alert("smoking", 32.4, ["CB", "CC", "CD"], appearance="검은 상의를 입은 사람입니다.")
    assert text == "[흡연 의심] 00:32 · 카메라 CB 외 2대 · 검은 상의를 입은 사람입니다"


def test_format_alert_mobility_single_camera():
    assert format_alert("entry", 12, ["CA"], aid="휠체어") == "[교통약자 입장] 00:12 · 카메라 CA · 휠체어"
    # 흡연 알림에는 보조기구를 쓰지 않는다
    assert "휠체어" not in format_alert("smoking", 1, ["CA"], aid="휠체어")


def test_format_alert_rejects_bad_input():
    with pytest.raises(ValueError):
        format_alert("fall", 0, ["CA"])
    with pytest.raises(ValueError):
        format_alert("stop", 0, [])
