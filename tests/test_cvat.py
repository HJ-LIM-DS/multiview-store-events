"""CVAT XML -> 통일 클립 라벨 변환 테스트 (실제 데이터 구조를 줄인 가짜 XML 사용)."""

import xml.etree.ElementTree as ET

from msevents.data.cvat import JOINTS, build_clip_annotation

XML = """<?xml version='1.0' encoding='utf-8'?>
<annotations>
  <meta><task><size>10</size><original_size><width>1920</width><height>1080</height></original_size></task></meta>
  <track id="0" label="weak pedestrian" source="manual">
    <box frame="2" outside="0" occluded="0" keyframe="1" xtl="10" ytl="20" xbr="30" ybr="80" z_order="0">
      <attribute name="ID">1</attribute><attribute name="age group">advanced age</attribute>
    </box>
    <box frame="3" outside="0" occluded="0" keyframe="1" xtl="12" ytl="20" xbr="32" ybr="80" z_order="0">
      <attribute name="ID">1</attribute><attribute name="age group">advanced age</attribute>
    </box>
    <box frame="4" outside="1" occluded="0" keyframe="1" xtl="12" ytl="20" xbr="32" ybr="80" z_order="0">
      <attribute name="ID">1</attribute><attribute name="age group">advanced age</attribute>
    </box>
  </track>
  <track id="1" label="cane" source="manual">
    <box frame="2" outside="0" occluded="0" keyframe="1" xtl="25" ytl="50" xbr="28" ybr="80" z_order="0"></box>
  </track>
  <track id="2" label="smoke_start" source="manual">
    <box frame="5" outside="0" occluded="0" keyframe="1" xtl="0" ytl="0" xbr="1" ybr="1" z_order="0">
      <attribute name="ID">1</attribute><attribute name="gender">female</attribute>
    </box>
    <box frame="6" outside="1" occluded="0" keyframe="1" xtl="0" ytl="0" xbr="1" ybr="1" z_order="0"/>
  </track>
  <track id="3" label="smoke_end" source="manual">
    <box frame="8" outside="0" occluded="0" keyframe="1" xtl="0" ytl="0" xbr="1" ybr="1" z_order="0"/>
    <box frame="9" outside="1" occluded="0" keyframe="1" xtl="0" ytl="0" xbr="1" ybr="1" z_order="0"/>
  </track>
  <track id="4" label="Right  hip" source="manual">
    <points frame="5" outside="0" occluded="0" keyframe="1" points="100,200" z_order="0"/>
  </track>
  <track id="5" label="Center head" source="manual">
    <points frame="5" outside="0" occluded="0" keyframe="1" points="110,50" z_order="0"/>
    <points frame="6" outside="0" occluded="0" keyframe="1" points="111,51" z_order="0"/>
  </track>
</annotations>
"""


def _ann():
    return build_clip_annotation("clip", ET.fromstring(XML))


def test_meta():
    ann = _ann()
    assert (ann["n_frames"], ann["width"], ann["height"]) == (10, 1920, 1080)


def test_outside_frames_are_dropped():
    person = _ann()["people"][0]
    assert person["frames"] == [2, 3]  # frame 4는 outside="1"이라 빠져야 한다
    assert person["identity"] == "1"
    assert person["attrs"] == {"age group": "advanced age"}


def test_aids_and_smoking_events():
    ann = _ann()
    assert [a["label"] for a in ann["aids"]] == ["cane"]
    assert ann["smoking"] == [{"start": 5, "end": 8}]
    assert ann["smoker_attrs"] == {"gender": "female"}


def test_keypoints_regrouped_by_frame():
    kp = _ann()["keypoints"]
    assert kp["frames"] == [5, 6]
    hip, head = JOINTS.index("Right hip"), JOINTS.index("Center head")  # 'Right  hip' 공백 정리 확인
    assert kp["points"][0][hip] == [100.0, 200.0]
    assert kp["points"][0][head] == [110.0, 50.0]
    assert kp["points"][1][hip] is None  # frame 6에는 hip이 없다
