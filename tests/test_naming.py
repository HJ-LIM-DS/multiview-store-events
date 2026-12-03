"""파일명 해석 테스트."""

import pytest

from msevents.data.naming import parse_clip_name


def test_smoking_name():
    n = parse_clip_name("C_3_10_10_BU_DYA_08-04_11-53-22_CA_RGB_DF2_F2")
    assert n.scenario == "smoking"
    assert n.scenario_no == 10
    assert n.store == "BU_DYA"
    assert n.session == "BU_DYA_08-04_11-53-22"
    assert n.camera == "CA"
    assert n.actor_code == "F2"


def test_mobility_names_with_two_camera_styles():
    a = parse_clip_name("C_3_14_01_BU_DYA_07-19_14-34-34_a_DF6_M2")
    b = parse_clip_name("C_3_14_71_BU_DYB_10-13_10-45-53_CA_DF2_M4")
    assert (a.scenario, a.camera, a.scenario_no) == ("mobility", "a", 1)
    assert (b.scenario, b.camera, b.session) == ("mobility", "CA", "BU_DYB_10-13_10-45-53")


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        parse_clip_name("random_video_name")
